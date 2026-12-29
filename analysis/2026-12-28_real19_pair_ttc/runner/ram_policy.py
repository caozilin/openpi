"""Storage gates for the 1228 real-robot jobs. This module does not select or signal other jobs."""
from pathlib import Path
import datetime,json,os,shutil,subprocess as sp,sys,time
ROOT=Path('/root/czl/runs/real19_pair_ttc_20261228')
G=2**30
LIMITS={'pair':(192,156),'spar':(272,240)}
MOUNTS={'pair':{j+'/'+p:n for j in ('tokens','original') for p,n in (('checkpoints',22),('weights',12))},
        'spar':{'spar/weights':24,'spar/restart':216}}
def require(test,why):
    if not test:raise RuntimeError(why)
def avail():
    return int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])*1024
def cgroup():
    rel=next(s.split('::')[1] for s in Path('/proc/self/cgroup').read_text().splitlines() if s.startswith('0::'))
    d=Path('/sys/fs/cgroup')/rel.lstrip('/')
    ceiling=(d/'memory.max').read_text().strip() if (d/'memory.max').exists() else 'max'
    if ceiling=='max':return (0,0)
    stat=dict((k,int(v)) for k,v in map(str.split,(d/'memory.stat').read_text().splitlines()))
    charged=int((d/'memory.current').read_text())
    # File cache can be reclaimed. tmpfs, anon and pinned pages must be budgeted.
    return int(ceiling),max(0,charged-max(0,stat['file']-stat['shmem']))
def sample():
    limit,used=cgroup()
    return dict(host=avail(),disk=shutil.disk_usage(ROOT).free,run=shutil.disk_usage('/run').free,
                limit=limit,used=used)
def emit(phase,**extra):
    print(json.dumps(dict(time=datetime.datetime.now().astimezone().isoformat(),phase=phase,**extra)),flush=True)
def start_ok(kind,s):
    floor,limit=LIMITS[kind]
    return (s['host']>=floor*G and s['limit']==limit*G and s['used']<=8*G
            and s['disk']>=16*G and (kind!='pair' or s['run']>5*G))
def save_ok(kind,s,space):
    # Additional bytes for a serialized Orbax save plus CPU export, or a full next FP32
    # generation plus export. The previous generation is already charged in s.
    extra,ck,w=(48,11,7) if kind=='pair' else (118,108,6)
    return (s['limit']==LIMITS[kind][1]*G and s['host']>=(extra+36)*G
            and s['limit']-s['used']>=extra*G and space[0]>=ck*G and space[1]>=w*G
            and s['disk']>=(13 if kind=='pair' else 4)*G)
def check_mount(rel,cap):
    path=ROOT/rel
    require(path.resolve()==path and path.is_mount(),'not a mount '+rel)
    info=sp.check_output(['findmnt','-n','-o','FSTYPE,SOURCE','--mountpoint',str(path)],text=True).split()
    require(info==['tmpfs','czl-real19-'+rel.replace('/','-')],'unrecognized mount '+rel)
    require(shutil.disk_usage(path).total==cap*G,'unexpected mount size')
    return shutil.disk_usage(path).free
def mount(kind):
    for rel,cap in MOUNTS[kind].items():
        path=ROOT/rel
        require(path.resolve()==path and path.parent.is_dir(),'unsafe target')
        if not path.is_mount():
            path.mkdir(mode=0o700,exist_ok=True)
            require(not any(path.iterdir()),'refuse to obscure data')
            sp.run(['mount','-t','tmpfs','-o',f'size={cap}G,mode=0700,nodev,nosuid,noexec',
                    'czl-real19-'+rel.replace('/','-'),str(path)],check=True)
        check_mount(rel,cap)
        require(not any(path.iterdir()),'existing run')
        emit('mount',rel=rel,cap_gib=cap)
def gate(kind,stage):
    from select_gpus import snapshot
    require(Path.cwd()==ROOT and Path(__file__).resolve()==ROOT/'ram_policy.py','wrong directory')
    require(cgroup()[0]==LIMITS[kind][1]*G,'service memory cap missing')
    while True:
        s=sample()
        try:
            idle=snapshot('ram-'+kind+'-1')
            ok=start_ok(kind,s)
            emit('waiting',job=kind,stage=stage,idle=sorted(idle),resources=s,capacity_ok=ok)
            if ok and set(idle)==set(range(8)):
                time.sleep(3)
                if snapshot('ram-'+kind+'-2')==idle and start_ok(kind,sample()):
                    mount(kind)
                    if start_ok(kind,sample()) and snapshot('ram-'+kind+'-3')==idle:
                        emit('admitted',job=kind,stage=stage,resources=sample())
                        return
        except sp.CalledProcessError as e:
            emit('resource_check_error',reason=str(e))
        time.sleep(30)
def save_sample(job):
    kind='spar' if job=='spar' else 'pair'
    paths=[job+'/'+p for p in (('restart','weights') if kind=='spar' else ('checkpoints','weights'))]
    space=[check_mount(rel,MOUNTS[kind][rel]) for rel in paths]
    s=sample()
    return save_ok(kind,s,space),s,space
def pi(job,mode,probe):
    import train,pair
    require(Path(train.__file__).resolve()==ROOT/'code/scripts/train.py' and pair.RUN==ROOT,'unexpected trainer')
    config=pair.recipe(job,mode=='resume')
    require(json.loads((ROOT/job/'effective-config.json').read_text())==json.loads(json.dumps(pair.describe(job,config))),'recipe')
    if job=='tokens':pair.data_loader.create_torch_dataset=pair.paired
    inner=train._checkpoints.save_state
    def guarded(manager,state,loader,step,**kwargs):
        # Entered under the original pair.py save.lock.
        while True:
            ok,s,space=save_sample(job)
            emit('save' if ok else 'save_wait',job=job,step=step,resources=s,free=space)
            if ok:break
            time.sleep(20)
        return inner(manager,state,loader,step,**kwargs)
    train._checkpoints.save_state=guarded
    if probe:
        emit('probe_ok',job=job,fsdp=config.fsdp_devices,batch=config.batch_size)
        return
    pair.launch(job,config)
def spar(step,probe):
    sys.path.insert(0,str(ROOT/'spar/code'))
    import train,restart,torch,torch.distributed as dist
    require(train.root==ROOT/'spar' and Path(train.__file__).resolve()==ROOT/'spar/code/train.py','unexpected SPAR trainer')
    old=train.save
    check=restart.checkroom
    def reserve():
        check()
        require(avail()>=36*G,'external memory pressure during write, preserve last committed restart')
    restart.checkroom=reserve
    def save(state,step):
        flag=torch.zeros(1,device=state[1],dtype=torch.int32)
        while True:
            if train.rank==0:
                ok,s,space=save_sample('spar')
                emit('save' if ok else 'save_wait',job='spar',step=step,resources=s,free=space)
                flag.fill_(int(ok))
            dist.broadcast(flag,src=0)
            if flag.item():break
            time.sleep(20)
        return old(state,step)
    train.save=save
    if probe:
        emit('probe_ok',job='spar',batch=train.cfg['batch'])
        return
    sys.argv=[str(ROOT/'spar/code/train.py'),str(step)]
    train.main()
def test():
    for k,(floor,lim) in LIMITS.items():
        s=dict(host=floor*G,limit=lim*G,used=0,disk=16*G,run=6*G)
        assert start_ok(k,s) and not start_ok(k,{**s,'host':floor*G-1})
        assert not start_ok(k,{**s,'limit':0})
        assert not start_ok(k,{**s,'disk':16*G-1})
        assert not start_ok(k,{**s,'host':103*G})
        space=[216*G,12*G]
        assert save_ok(k,s,space) and not save_ok(k,s,[0,12*G])
        assert not save_ok(k,{**s,'host':(84 if k=='pair' else 154)*G-1},space)
        assert not save_ok(k,{**s,'used':(lim-1)*G},space)
        assert not save_ok(k,s,[216*G,5*G])
    emit('boundary_tests_passed')
if __name__=='__main__':
    op=sys.argv[1]
    if op=='test':test()
    elif op=='gate':gate(*sys.argv[2:])
    elif op=='pi':pi(sys.argv[2],sys.argv[3],sys.argv[3]=='probe')
    elif op=='spar':spar(sys.argv[2],sys.argv[2]=='probe')
    else:raise ValueError(op)
