"""Additional non-reentrant checkpoint boundaries for long 1228 sequences.

Only changes activation lifetimes. Frozen upstream forward methods remain on
disk. Group loop indices must be captured independently for backward replay.
"""
import ast,hashlib,inspect
from pathlib import Path
from torch.utils.checkpoint import checkpoint
import torch
EXPECTED='762feb6c7426a7f15b5bf830df54c07438bf9e7c27b8cdb23179045920412c3b'
def grouped_forward(source,cls,namespace):
    is_text=cls=='Qwen3_5TextModel'
    container=next(x for x in source.body if isinstance(x,ast.ClassDef) and x.name==cls)
    method=next(x for x in container.body if getattr(x,'name','')=='forward')
    loops=[x for x in method.body if isinstance(x,ast.For)]
    assert len(loops)==1 and len(loops[0].body)==1
    old=loops[0]
    idx=method.body.index(old)
    assert ast.unparse(old.target)==('(i, decoder_layer)' if is_text else 'blk')
    assert ast.unparse(old.body[0].targets[0])=='hidden_states'
    # Keep the upstream layer call with all attention, position and cache arguments.
    body=ast.parse("""
for first in range(0,len(collection),3):
    def run_group(hidden_states,first=first):
        for i in range(first,min(first+3,len(collection))):
            layer=collection[i]
        return hidden_states
    hidden_states=_real19_checkpoint(run_group,hidden_states,use_reentrant=False)
""".replace('collection','self.layers[:self.config.num_hidden_layers]' if is_text else 'self.blocks').replace('layer=', 'decoder_layer=' if is_text else 'blk=')).body
    body[0].body[0].body[0].body.append(old.body[0])
    method.body[idx:idx+1]=body
    # The config/default wrappers on the installed forward also run here.
    method.decorator_list=[x for x in method.decorator_list if ast.unparse(x)!='auto_docstring']
    env=dict(namespace,_real19_checkpoint=checkpoint)
    tree=ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[]))
    exec(compile(tree,'<real19-checkpoint-groups>','exec'),env)
    return env['forward']
def enable():
    from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
    code=Path(hf.__file__).read_bytes()
    assert hashlib.sha256(code).hexdigest()==EXPECTED
    src=ast.parse(code)
    for name in ('Qwen3_5VisionModel','Qwen3_5TextModel'):
        cls=getattr(hf,name)
        cls.forward=grouped_forward(src,name,vars(hf))
def check():
    from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
    import torch.nn as nn
    from types import SimpleNamespace
    torch.set_num_threads(1)
    torch.manual_seed(42)
    # Execute each transformed loop independently with eight checkpointed toy layers.
    for key,loop in [('Qwen3_5TextModel','for i,decoder_layer in enumerate(self.layers[:self.config.num_hidden_layers]):\n            hidden_states=decoder_layer(hidden_states)'),
                     ('Qwen3_5VisionModel','for blk in self.blocks:\n            hidden_states=blk(hidden_states)')]:
        code='class '+key+':\n    def forward(self,hidden_states):\n        '+loop+'\n        return hidden_states\n'
        grouped=grouped_forward(ast.parse(code),key,{})
        class Check(nn.Linear):
            def forward(self,x):
                return checkpoint(nn.functional.linear,x,self.weight,self.bias,use_reentrant=False).tanh()
        layers=nn.ModuleList([Check(8,8) for j in range(8)])
        model=SimpleNamespace(layers=layers,blocks=layers,config=SimpleNamespace(num_hidden_layers=8))
        x=torch.randn(4,8,requires_grad=True)
        y=x
        for layer in layers:y=layer(y)
        a=torch.autograd.grad(y.sum(),[x,*layers.parameters()])
        with torch.autograd.graph.save_on_cpu(pin_memory=False):z=grouped(model,x)
        b=torch.autograd.grad(z.sum(),[x,*layers.parameters()])
        assert torch.equal(y,z) and all(torch.equal(t,u) for t,u in zip(a,b))
    enable()
    print('Upstream SHA and grouped layers checked, output and gradient parity succeeded.')
if __name__=='__main__':check()
