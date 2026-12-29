"""V6 full fine-tuning, streaming exports, rolling exact FP32 master and Adam states."""
import ctypes,gc,hashlib,json,os,struct,sys,time
from pathlib import Path
import torch
from torch.distributed.tensor import DTensor
import torch.distributed as dist
import full
from pack import Export,sha,BLOCK
from restart import avail,GIB,restart,recover,atomic
root=Path(__file__).resolve().parents[1]
cfg=json.loads((root/'training_request.json').read_text())
base=Path(cfg['base_local_path'])/'model.safetensors'
rank=int(os.environ['LOCAL_RANK'])
def sync():
    dist.barrier(device_ids=[rank])
def trim():
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    torch._C._host_emptyCache()
    ctypes.CDLL(None).malloc_trim(0)
def export(policy,step):
    folder=root/'weights'
    if rank==0:folder.mkdir(exist_ok=True)
    with base.open('rb') as f:
        n=f.read(8);data=f.read(struct.unpack('<Q',n)[0])
    layout=json.loads(data);layout.pop('__metadata__',None)
    params=dict(policy.named_parameters())
    assert params.keys()==layout.keys() and len(params)==760
    offset=8+len(data)
    if rank==0:
        target=folder/f'step_{step:04}.delta.zst'
        assert not target.exists()
        tmp=target.with_suffix('.pending')
        fd=Export(base,tmp)
        fd.write(n+data)
    sync()
    with torch.no_grad():
        for k,d in sorted(layout.items(),key=lambda kv:kv[1]['data_offsets'][0]):
            param=params[k]
            assert list(param.shape)==d['shape']
            dtype={'BF16':torch.bfloat16,'F32':torch.float32}[d['dtype']]
            t=param.detach().to(dtype=dtype).full_tensor()
            if rank==0:
                assert fd.tell()==offset+d['data_offsets'][0]
                for v in t.view(-1).split(8*1024**2):
                    fd.write(v.cpu().contiguous().view(torch.uint8).numpy())
                del v
                assert fd.tell()==offset+d['data_offsets'][1]
            del t
    if rank==0:
        digest=fd.close()
        tmp.replace(target)
        info=dict(step=step,archive=str(target),bytes=target.stat().st_size,archive_sha256=sha(target),checkpoint_sha256=digest,
                  base_sha256=cfg['base_safetensors_sha256'],block_bytes=BLOCK,roundtrip_verified=True,mode='full',
                  tensors=760,params=9409813744,plan_sha256=cfg['plan_sha256'],labels_sha256=cfg['labels_sha256'])
        atomic(root/f'archived_{step}.json',info)
        print('EXPORTED',info,flush=True)
    sync()
def save(state,step):
    _,device,_,_,_,policy,wrap,opt=state
    opt.zero_grad(set_to_none=True)
    for mod in wrap.modules():
        if isinstance(mod,torch.distributed.fsdp.FSDPModule):mod.reshard()
    assert all(isinstance(t,DTensor) and t in opt.state for t in policy.parameters())
    trim();sync()
    export(policy,step)
    trim();sync()
    # A verified previous restart remains available during all writes.
    if step<=800:
        if rank==0:print('HOST_BEFORE_RESTART',step,avail()/GIB,flush=True)
        restart(root,state,cfg,step)
    if rank==0:
        atomic(root/f'committed_{step}.json',dict(step=step,time=time.time()))
        prev=step-100
        if 100<=prev<=400:
            old=root/'weights'/f'step_{prev:04}.delta.zst'
            info=json.loads((root/f'archived_{prev}.json').read_text())
            assert info['roundtrip_verified'] and str(old)==info['archive'] and not old.is_symlink() and sha(old)==info['archive_sha256']
            old.unlink()
            print('RETIRED',prev,flush=True)
    trim();sync()
def main():
    start=int(sys.argv[1])
    assert start in range(0,800,100)
    metrics=root/'metrics.jsonl'
    assert (len(metrics.read_bytes().splitlines()) if metrics.exists() else 0)==start
    raw=(root/'plan.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==cfg['plan_sha256']
    draws=json.loads(raw);assert len(draws)==800
    state=full.setup(root)
    if start:recover(root,state,cfg,start)
    sync();trim()
    if rank==0:print('READY',start+1,800,flush=True)
    # End-to-end single process group, no artificial pauses between 100-step intervals.
    for step in range(start+1,801):
        row=full.update(state,root,step,draws[step-1])
        if rank==0:
            row['available_gib']=round(avail()/GIB,2)
            with metrics.open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        if step%100==0:save(state,step)
    sync()
    dist.destroy_process_group()
if __name__=='__main__':main()
