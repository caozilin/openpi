"""Compare original and grouped Transformers outputs and parameter gradients on small CPU examples."""
import torch
from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
from grouping import enable
torch.set_num_threads(1)
torch.manual_seed(42)
base='/root/czl/SPAR-9B-CoSFT'
tc=hf.Qwen3_5TextConfig.from_pretrained(base)
tc.hidden_size=64;tc.intermediate_size=128;tc.head_dim=32
tc.num_hidden_layers=7;tc.num_attention_heads=2;tc.num_key_value_heads=1
tc.layer_types=['full_attention']*7;tc.vocab_size=128
tc.use_cache=False;tc.pad_token_id=None
vc=hf.Qwen3_5VisionConfig(depth=7,hidden_size=64,intermediate_size=128,num_heads=2,
             patch_size=4,spatial_merge_size=2,temporal_patch_size=2,out_hidden_size=64,num_position_embeddings=64)
models=[(hf.Qwen3_5TextModel(tc),dict(input_ids=torch.randint(0,128,(1,16)),use_cache=False)),
        (hf.Qwen3_5VisionModel(vc),dict(hidden_states=torch.randn(32,96),grid_thw=torch.tensor([[1,4,4],[1,4,4]])))]
def grads(model,inputs):
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.train()
    model.zero_grad(set_to_none=True)
    with torch.autograd.graph.save_on_cpu(pin_memory=False):
        res=model(**inputs)
        y=getattr(res,'pooler_output',None)
        if y is None:y=res.last_hidden_state
    y.square().sum().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    return [y.detach().clone(),*[p.grad.detach().clone() for p in model.parameters()]]
orig=[grads(m,x) for m,x in models]
enable()
for (model,inputs),ref in zip(models,orig):
    cur=grads(model,inputs)
    assert len(ref)==len(cur) and all(torch.equal(x,y) for x,y in zip(cur,ref))
    print('PARITY',type(model).__name__,len(ref)-1,flush=True)
