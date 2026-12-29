"""Only the pinned training launcher may be signalled after a verified first checkpoint."""
import fcntl,json,math,os,signal,subprocess,sys,time
from pathlib import Path
from common import R,T,TRAIN_SHA,read,digest,commit,checkpoint
from recipe import lr_at
stages=read(R/'config.json')['checkpoints']

def validate_metrics(path,step):
    rows=[]
    with path.open() as fp:
        for line in fp:
            if not line.endswith('\n'): break
            rows.append(json.loads(line))
            if len(rows)==step: break
    assert len(rows)==step
    cfg=read(R/'config.json')
    for i,x in enumerate(rows,1):
        assert x['step']==i and math.isclose(x['lr'],lr_at(cfg,i),rel_tol=1e-9)
        assert x['nominal']+x['tolerance']==84
        assert x['tolerance']==(i*84*33+50)//100-((i-1)*84*33+50)//100
        assert all(math.isfinite(v) for v in x.values())
    probes=[x['step'] for x in rows if 'fixed/first5_mm' in x]
    assert probes==[i for i in cfg['monitor']['steps'] if i<=step]
    for i in probes:
        folder=(T if i<=3000 else R)/'probes'/str(i)
        assert len(read(folder/'records.json'))==64 and len(list(folder.glob('*.npz')))==64
    return dict(steps=step,probes=probes,counts={k:sum(r[k] for r in rows) for k in ('nominal','tolerance')},last=rows[-1])

def verify(step):
    import torch
    assert step in stages and digest(T/'request.sha256')==TRAIN_SHA
    base=T if step==3000 else R
    md=validate_metrics(base/'metrics.jsonl',step)
    folder=checkpoint(step)
    path=folder/'files.sha256'
    expected={p:h for h,p in (l.split() for l in (base/'outputs.sha256').read_text().splitlines())}
    assert expected[str(path.relative_to(base))]==digest(path)
    files={p:h for h,p in (l.split() for l in path.read_text().splitlines())}
    assert set(files)=={'metadata.json','pytorch_model.pt'}|{'rank%d.pt'%i for i in range(7)}
    for p,h in files.items(): assert digest(folder/p)==h,p
    m=read(folder/'metadata.json')
    assert m['step']==step and m['workers']==2 and m['config']==read(R/'config.json')==read(T/'config.json')
    assert m['statistics']==read(R/'stats.json')==read(T/'stats.json')
    assert m['request_sha256']==digest(base/'request.sha256')
    def load(p): return torch.load(folder/p,weights_only=True,mmap=True,map_location="cpu")
    w=load("pytorch_model.pt")
    schema=read(T/'params.json')
    assert len(w)==1419 and w.keys()==schema.keys()
    for k,v in w.items(): assert [list(v.shape),str(v.dtype)]==schema[k][:2]
    del w
    state_count=0
    for rank in range(7):
        d=load('rank%d.pt'%rank)
        assert (d['rank'],d['step'],d['world'])==(rank,step,7)
        assert all(k in d for k in ('cpu_rng','gpu_rng','python_rng'))
        opt=d['optimizer']
        group=opt['param_groups'][0]
        assert math.isclose(group['lr'],lr_at(m['config'],step))
        assert list(group['betas'])==m['config']['adamw']['betas']
        assert opt['state'] and all(int(v['step'])==step and v['exp_avg'].shape==v['exp_avg_sq'].shape for v in opt['state'].values())
        count=sum(v['exp_avg'].numel() for v in opt['state'].values())
        assert count==read(T/f'rank{rank}.json')['local_parameters'],(rank,count)
        state_count+=count
        del d,opt
    assert state_count==m['config']['trainable_parameters']
    commit(R/f'weights_{step}.json',dict(step=step,sha=files['pytorch_model.pt'],manifest=digest(path),source=str(folder),optimizer_numel=state_count))
    commit(R/f'metrics_{step}.json',md)
    print("verified",step,state_count,flush=True)

def proc(pid,ticks,ppid):
    p=Path('/proc')/str(pid)
    st=(p/'stat').read_text().split()
    assert p.stat().st_uid==os.getuid() and int(st[21])==ticks and int(st[3])==ppid and st[2]!='Z',pid
    return (p/'cmdline').read_bytes().split(b'\0')

def identity():
    assert digest(T/'request.sha256')==TRAIN_SHA
    assert int((T/'torchrun.pid').read_text())==3213922 and int((T/'pid').read_text())==3213894
    assert (T/'phase').read_text().strip()=='training' and not (T/'exit.status').exists()
    with (T/'train.lock').open('r') as fp:
        try: fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: pass
        else: raise RuntimeError('training lock absent')
    assert b'launch.sh' in proc(3213894,607430471,1)
    path=os.fsencode(T/'train.py')
    args=proc(3213922,607430502,3213894)
    assert b'torch.distributed.run' in args and path in args
    active=set(subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).split())
    for rank in range(7):
        pid=3213987+rank
        assert read(T/f'rank{rank}.json')['pid']==pid and str(pid) in active
        assert path in proc(pid,607430787,3213922)
    print("original seven ranks, GPU, command, lock and ticks verified",flush=True)

def handoff():
    if (R/'handoff.json').exists():
        assert (R/'metrics.jsonl').is_file()
        return
    while True:
        assert not (T/'exit.status').exists()
        if (T/'outputs.sha256').exists() and (checkpoint(3000)/'files.sha256').is_file():
            if len((T/'metrics.jsonl').read_text().splitlines())>=3000: break
        time.sleep(2)
    identity()
    verify(3000)
    lines=(T/'metrics.jsonl').read_text().splitlines(True)
    assert 3000<=len(lines)<3100 and lines[2999].endswith('\n')
    assert not (T/'outputs/step_06000').exists()
    with (R/'metrics.jsonl').open('x') as fp:
        fp.writelines(lines[:3000])
    subprocess.run(['sha256sum','--quiet','-c','request.sha256'],cwd=T,check=True)
    subprocess.run(['sha256sum','--quiet','-c','inputs.sha256'],cwd=T,check=True)
    identity()
    print('validated handoff, SIGTERM only to torchrun 3213922',flush=True)
    os.kill(3213922,signal.SIGTERM)
    for _ in range(300):
        if (T/'exit.status').exists() and not Path('/proc/3213922').exists(): break
        time.sleep(1)
    else: raise RuntimeError('original launcher did not exit')
    subprocess.run(['flock','-w','120',str(T/'train.lock'),'true'],check=True)
    lines=(T/'metrics.jsonl').read_text().splitlines(True)
    assert (R/'metrics.jsonl').read_text()==''.join(lines[:3000])
    commit(R/'handoff.json',dict(source=str(T),checkpoint=3000,original_exit=int((T/'exit.status').read_text()),
            original_rows=len(lines),tail_excluded=max(0,len(lines)-3000),original_log=digest(T/'metrics.jsonl')))
    print("transferred first 3000. Original rows",len(lines),flush=True)

if __name__=='__main__':
    arg=sys.argv[1]
    if arg=='identity': identity()
    elif arg=='handoff': handoff()
    else: verify(int(arg))
