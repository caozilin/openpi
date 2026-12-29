"""SPAR 1228 memory-only retry. Reuse the original update, training, and saving functions."""
import sys, os, json, time, ctypes
from pathlib import Path
from functools import wraps
ROOT=Path('/root/czl/runs/real19_pair_ttc_20261228')
R=ROOT/'spar'
sys.path[:0]=[str(R/'code'),str(ROOT)]
import torch
from torch.distributed.tensor import DTensor
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

def which_moments(longest):
    # Per-rank and local only. All ranks still process the full unchanged step plan.
    if longest >= 32000: return ('exp_avg','exp_avg_sq')
    if longest >= 22000: return ('exp_avg_sq',)
    return ()

@torch.no_grad()
def park(opt,keys,testing=False):
    stored=[]
    for param,st in opt.state.items():
        for key in keys:
            v=st[key]
            assert isinstance(v,DTensor) and isinstance(param,DTensor)
            assert v.device_mesh==param.device_mesh and v.placements==param.placements
            assert v.shape==param.shape and v.dtype==torch.float32 and v.device==param.device
            local=v.to_local()
            assert local.is_contiguous() and (testing or local.is_cuda)
            host=local.detach().to(device='cpu',copy=True)
            stored.append((param,key,host,v.stride()))
            del st[key],local,v,host
    return stored

@torch.no_grad()
def unpark(opt,stored,verify=False):
    while stored:
        param,key,host,stride=stored.pop()
        st=opt.state[param]
        assert key not in st
        local=host.to(device=param.device,copy=True)
        t=DTensor.from_local(local,param.device_mesh,param.placements,run_check=False,shape=param.shape,stride=stride)
        if verify:
            assert torch.equal(t.to_local().cpu().reshape(-1).view(torch.uint8),host.reshape(-1).view(torch.uint8))
        st[key]=t
        del local,host,t
    ctypes.CDLL(None).malloc_trim(0)

def install(full,verify):
    old=full.update
    @wraps(old)
    def update(state,root,step,plan):
        rank,device,_,_,lens,_,_,opt=state
        longest=max(lens[k]['total_tokens'] for k in plan[rank])
        keys=which_moments(longest)
        if not keys or not opt.state:
            return old(state,root,step,plan)
        assert len(opt.state)==760
        t0=time.monotonic()
        stored=park(opt,keys)
        assert len(stored)==len(keys)*760
        size=sum(t.numel()*t.element_size() for _,_,t,_ in stored)
        elapsed=time.monotonic()-t0
        restored=[]
        def before_step(optimizer,args,kwargs):
            t1=time.monotonic()
            assert optimizer is opt and not restored
            unpark(opt,stored,verify)
            restored.append(time.monotonic()-t1)
        hook=opt.register_step_pre_hook(before_step)
        try:
            row=old(state,root,step,plan)
        finally:
            hook.remove()
        assert not stored and len(restored)==1
        if rank==0:
            row['rank0_park_bytes']=size
            row['rank0_park_seconds']=elapsed
            row['rank0_unpark_seconds']=restored[0]
        if verify:
            print('MOMENTS_VERIFIED',rank,step,longest,size,flush=True)
        return row
    full.update=update

def cpu_check():
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        dist.init_process_group('gloo',rank=0,world_size=1,init_method='file://'+tmp+'/init')
        try:
            mesh=init_device_mesh('cpu',(1,))
            from torch.distributed.tensor import Shard
            def tensor(x):return DTensor.from_local(x.clone(),mesh,[Shard(0)],run_check=False)
            a=torch.nn.Parameter(tensor(torch.arange(128,dtype=torch.float32).view(16,8)))
            b=torch.nn.Parameter(tensor(a.to_local().detach()))
            A,B=(torch.optim.AdamW([p],lr=.001,foreach=False) for p in (a,b))
            for i,n in enumerate((15000,25000,46015,32000,21999,22000,40000)):
                a.grad=tensor(torch.cos(torch.arange(128).view(16,8)+i))
                b.grad=tensor(a.grad.to_local())
                A.step()
                if which_moments(n):
                    st=park(B,which_moments(n),True)
                    assert len(st)==len(which_moments(n))
                    hook=B.register_step_pre_hook(lambda opt,args,kw:unpark(opt,st,True))
                B.step()
                if which_moments(n):hook.remove()
                assert torch.equal(a.to_local(),b.to_local())
                for key in ('exp_avg','exp_avg_sq'):
                    assert torch.equal(A.state[a][key].to_local(),B.state[b][key].to_local())
                assert A.state[a]['step'].item()==B.state[b]['step'].item()==i+1
            print('CPU_EQUIVALENCE_7_UPDATES_OK',flush=True)
        finally:
            dist.destroy_process_group()

if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='cpu-check':
        cpu_check()
        sys.exit(0)
    assert mode in ('preflight','formal') and Path.cwd()==R
    import full,ram_policy
    assert Path(full.__file__).resolve()==R/'code/full.py'
    assert Path(ram_policy.__file__).resolve()==ROOT/'ram_policy.py'
    install(full,mode=='preflight')
    if mode=='preflight':
        state=full.setup(R)
        longest=sorted(range(380),key=lambda i:state[4][i]['total_tokens'],reverse=True)[:16]
        ordinary=json.loads((R/'plan.json').read_bytes())[0]
        stress=[[longest[j+8],longest[j]] for j in range(8)]
        for i,p in enumerate([ordinary,stress,ordinary],1):
            full.update(state,R,i,p)
        dist.destroy_process_group()
    else:
        import train
        assert train.full is full
        ram_policy.spar(0,False)
