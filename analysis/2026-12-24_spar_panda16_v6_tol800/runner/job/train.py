"""Full SPAR Panda16 on the frozen 800-episode V6 schedule. FP32 optimizer state is rolled only after resuming."""
from full import setup,update,pack_single_episode,write_token_audit
from pathlib import Path
import os,json,torch,shutil,hashlib,math,sys,gc,struct,time
import torch.distributed as dist
from torch.distributed.tensor import DTensor
here=Path(__file__).resolve().parent
root=here.parent
cfg=json.loads((root/'training_request.json').read_bytes())
store=Path(cfg['extra_storage'])
end=int(sys.argv[1]);start=end-100
assert end in range(100,801,100)
rank=int(os.environ['LOCAL_RANK'])
scratch=root/'restart'
scratch.mkdir(exist_ok=True)
slot=scratch/f'live_{rank}.pt'
base=Path(cfg['base_local_path'])/'model.safetensors'
stage=root/f'ckpt_{end}'
def sync():
    dist.barrier(device_ids=[rank])
def log(*args):print(*args,flush=True)
def restore(state):
    _,device,_,_,_,policy,_,opt=state
    z=torch.load(slot,weights_only=True,map_location='cpu',mmap=True)
    assert z['step']==start and z['rank']==rank and z['plan']==cfg['plan_sha256']
    assert len(z['weights'])==len(z['moments'])==760
    with torch.no_grad():
        for k,t in policy.named_parameters():
            local=t.to_local()
            src=z['weights'][k]
            assert src.shape==local.shape and src.dtype==local.dtype==torch.float32
            local.copy_(src)
            fields=z['moments'][k]
            assert int(fields['step'].item())==start
            restored={'step':fields['step'].to(device)}
            for name in ('exp_avg','exp_avg_sq'):
                a=fields[name]
                assert a.shape==local.shape and a.dtype==torch.float32
                restored[name]=DTensor.from_local(a.to(device),t.device_mesh,t.placements,run_check=False,shape=t.shape,stride=t.stride())
            opt.state[t]=restored
    del z
    torch.cuda.synchronize()
    log('RESTORED',rank,start,len(opt.state))
def checkpoint(state):
    _,device,proc,rows,lengths,policy,wrapped,opt=state
    opt.zero_grad(set_to_none=True)
    gc.collect();torch.cuda.empty_cache()
    # Root is intentionally not resharded after the forward in FSDP2.
    # Restore all original optimizer parameter objects before materializing the state.
    for mod in wrapped.modules():
        if isinstance(mod,torch.distributed.fsdp.FSDPModule):
            mod.reshard()
    assert all(isinstance(t,DTensor) and t in opt.state for t in policy.parameters())
    gc.collect();torch.cuda.empty_cache()
    if rank==0:
        stage.mkdir()
        for file in base.parent.iterdir():
            if file.is_file() and file.name!='model.safetensors':
                (stage/file.name).symlink_to(file.resolve())
    sync()
    with base.open('rb') as f:
        n=f.read(8); data=f.read(struct.unpack('<Q',n)[0])
    layout=json.loads(data);layout.pop('__metadata__',None)
    params=dict(policy.named_parameters())
    assert params.keys()==layout.keys(),(params.keys()-layout.keys(),layout.keys()-params.keys())
    offset=8+len(data)
    if rank==0:
        target=stage/'model.pending'
        fd=target.open('xb')
        fd.write(n+data)
        digest=hashlib.sha256(n+data)
    with torch.no_grad():
        for k,d in sorted(layout.items(),key=lambda kv:kv[1]['data_offsets'][0]):
            param=params[k]
            assert list(param.shape)==d['shape']
            dtype={'BF16':torch.bfloat16,'F32':torch.float32}[d['dtype']]
            t=param.detach().to(dtype=dtype).full_tensor()
            if rank==0:
                raw=t.detach().cpu().contiguous().view(torch.uint8).numpy()
                assert fd.tell()==offset+d['data_offsets'][0]
                fd.write(raw);digest.update(raw)
                assert fd.tell()==offset+d['data_offsets'][1]
                del raw
            del t
    if rank==0:
        fd.close()
        assert target.stat().st_size==base.stat().st_size
        target.rename(stage/'model.safetensors')
        meta=dict(step=end,prompt_schema=cfg['prompt_schema'],labels_sha256=cfg['labels_sha256'],plan_sha256=cfg['plan_sha256'],
                  checkpoint_sha256=digest.hexdigest(),base_sha256=cfg['base_safetensors_sha256'],mode='full',params=9409813744,tensors=760)
        for p in [stage/'merge_receipt.json',root/f'receipt_{end}.json']:
            p.write_text(json.dumps(meta,indent=2))
        log('EXPORTED',meta)
    sync()
    if end<800:
        ws={};ms={}
        with torch.no_grad():
            for name,param in policy.named_parameters():
                ws[name]=param.to_local().detach().cpu().contiguous()
                st=opt.state[param]
                assert int(st['step'].item())==end
                ms[name]={'step':st['step'].detach().cpu().clone(),**{k:st[k].to_local().detach().cpu().contiguous() for k in ('exp_avg','exp_avg_sq')}}
        sync()
        # These slots are only a restart cache for this run. Every evaluated BF16 checkpoint is kept separately.
        if start:
            assert slot.is_file()
            slot.unlink()
        sync()
        tmp=slot.with_suffix('.writing')
        assert not tmp.exists()
        torch.save(dict(rank=rank,step=end,plan=cfg['plan_sha256'],weights=ws,moments=ms),tmp)
        assert tmp.stat().st_size>12*2**30
        tmp.replace(slot)
        log('RESTART_SLOT',rank,slot.stat().st_size)
        sync()
def main():
    metrics=root/'metrics.jsonl'
    assert (len(metrics.read_bytes().splitlines()) if metrics.exists() else 0)==start
    state=setup(root)
    if start:
        restore(state)
        _,device,proc,rows,lengths,policy,wrapped,opt=state
        assert len(opt.state)==760 and all(p in opt.state for p in policy.parameters())
    plan=(root/'plan.json').read_bytes()
    assert hashlib.sha256(plan).hexdigest()==cfg['plan_sha256']
    draws=json.loads(plan)
    sync()
    if rank==0:log('READY',start+1,end)
    for i in range(start+1,end+1):
        row=update(state,root,i,draws[i-1])
        if rank==0:
            with metrics.open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
    sync()
    checkpoint(state)
    sync()
    if rank==0:(root/f'train_{end}.ok').write_text(str(time.time()))
    dist.destroy_process_group()
if __name__=='__main__':main()
