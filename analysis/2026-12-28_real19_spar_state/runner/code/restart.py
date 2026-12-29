"""Chunked FP32 restart files in a private RAM disk. At most two generations, atomic eight-rank commit."""
import hashlib, json,os,shutil,subprocess as sp,time
from pathlib import Path
import numpy as np
CHUNK=4*1024**2
GIB=2**30
def avail():
    return int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])*1024
def atomic(p,value):
    tmp=p.with_suffix('.writing')
    with tmp.open('x') as f:
        json.dump(value,f,allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(p)
def encode(raw):
    return np.frombuffer(raw,'u1').reshape(-1,4).T.copy().tobytes()
def decode(raw):
    return np.frombuffer(raw,'u1').reshape(4,-1).T.copy().tobytes()
def checkroom():
    if avail()<13*GIB:
        raise RuntimeError('host memory reserve, previous checkpoint preserved')
def save(path,meta,items):
    digest=hashlib.sha256()
    desc=[]
    with path.open('xb') as f,sp.Popen(['zstd','-q','-1','-T1','-c'],stdin=sp.PIPE,stdout=f) as enc:
        for name,t in items:
            d=t.reshape(-1)
            desc.append([name,list(t.shape),d.numel()])
            for i in range(0,d.numel(),CHUNK):
                if i% (CHUNK*4)==0:checkroom()
                data=d[i:i+CHUNK].detach().cpu().numpy()
                assert data.dtype==np.float32 and np.isfinite(data).all()
                digest.update(data)
                enc.stdin.write(encode(data))
        enc.stdin.close()
        assert enc.wait()==0
        f.flush();os.fsync(f.fileno())
    report=dict(**meta,fields=desc,bytes=path.stat().st_size,raw_sha256=digest.hexdigest())
    load(path,report,None)
    return report
def load(path,report,items):
    if items is not None:import torch
    digest=hashlib.sha256()
    assert path.stat().st_size==report['bytes']
    with sp.Popen(['zstd','-q','-dc',str(path)],stdout=sp.PIPE) as dec:
        for name,shape,n in report['fields']:
            if items is not None:
                key,t=next(items)
                assert key==name and list(t.shape)==shape and t.numel()==n and t.is_contiguous()
                dest=t.detach().view(-1)
            for j in range(0,n,CHUNK):
                length=min(CHUNK,n-j)
                raw=dec.stdout.read(length*4)
                assert len(raw)==length*4
                data=decode(raw)
                digest.update(data)
                if items is not None:
                    dest[j:j+length].copy_(torch.frombuffer(bytearray(data),dtype=torch.float32))
        assert dec.stdout.read(1)==b'' and dec.wait()==0
    assert digest.hexdigest()==report['raw_sha256']
    if items is not None:assert next(items,None) is None
def tensors(policy,opt,step,init=False):
    import torch
    from torch.distributed.tensor import DTensor
    for key,param in policy.named_parameters():
        local=param.to_local()
        assert local.dtype==torch.float32 and local.is_contiguous()
        yield key+'.master',local
        if init:
            state={'step':torch.tensor(float(step),device=local.device,dtype=torch.float32)}
            opt.state[param]=state
        st=opt.state[param]
        assert int(st['step'].item())==step and st['step'].dtype==torch.float32
        for name in ('exp_avg','exp_avg_sq'):
            if init:
                st[name]=DTensor.from_local(torch.empty_like(local),param.device_mesh,param.placements,run_check=False,shape=param.shape,stride=param.stride())
            d=st[name].to_local()
            assert d.shape==local.shape and d.dtype==local.dtype
            yield key+'.'+name,d
def restart(root,state,cfg,step):
    import torch
    from torch.distributed import barrier
    rank,device,_,_,_,policy,wrap,opt=state
    folder=root/'restart'
    assert folder.is_mount() and folder.resolve()==folder
    sync=lambda:barrier(device_ids=[rank])
    prev=step-100
    if rank==0:
        if prev:assert json.loads((folder/'live.json').read_text())['step']==prev
        else:assert not (folder/'live.json').exists()
        (folder/str(step)).mkdir()
    sync()
    loc=folder/str(step)
    info=save(loc/f'{rank}.zst',dict(rank=rank,step=step,plan=cfg['plan_sha256'],labels=cfg['labels_sha256']),
              tensors(policy,opt,step))
    assert len(info['fields'])==3*760
    atomic(loc/f'{rank}.json',info)
    sync()
    if rank==0:
        docs=[json.loads((loc/f'{k}.json').read_text()) for k in range(8)]
        assert all(v['rank']==k and v['step']==step and v['plan']==cfg['plan_sha256'] and v['labels']==cfg['labels_sha256'] and v['bytes']==(loc/f'{k}.zst').stat().st_size for k,v in enumerate(docs))
        receipt=dict(step=step,total_bytes=sum(o['bytes'] for o in docs),sha256=[o['raw_sha256'] for o in docs],roundtrip_verified=True)
        atomic(folder/'live.json',receipt)
        atomic(root/f'restart_{step}.json',receipt)
        print('COMMITTED_RESTART',receipt,flush=True)
        if prev:
            old=folder/str(prev)
            assert old.is_dir() and not old.is_symlink()
            for k in range(8):
                for ext in ['zst','json']:(old/f'{k}.{ext}').unlink()
            old.rmdir()
    sync()
def recover(root,state,cfg,step):
    import torch
    rank,device,_,_,_,policy,wrap,opt=state
    loc=root/'restart'/str(step)
    live=json.loads((loc.parent/'live.json').read_text())
    info=json.loads((loc/f'{rank}.json').read_text())
    assert live['step']==info['step']==step and info['rank']==rank and info['plan']==cfg['plan_sha256']
    assert info['labels']==cfg['labels_sha256'] and live['sha256'][rank]==info['raw_sha256']
    with torch.no_grad():
        load(loc/f'{rank}.zst',info,tensors(policy,opt,step,init=True))
    assert len(opt.state)==760
    torch.cuda.synchronize()
    print('RESTORED',rank,step,flush=True)
