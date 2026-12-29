"""Enforce start.sh's existing storage and host-memory preflight while its original GPU selector waits.

The only signal target is this unlaunched run's specific selector child, pinned by pidfd.
Never signal the parent, the trainers, systemd units, or GPU occupants.
"""
from pathlib import Path
from datetime import datetime
import fcntl, hashlib, json, os, shutil, signal, sys, time

ROOT = Path('/root/czl/runs/real19_pair_ttc_20261228')
PARENT = (1457400,61714145,['/bin/bash','start.sh'])
SELECT = (1457723,61714763,['python3','select_gpus.py','8','gpu'])
CGROUP='0::/system.slice/czl-real19-pair-1228.service'
GIB=1024**3
TAG = 'capacity-1457723-61714763'
TOKEN = ROOT/(TAG+'.held')
def ready(disk,run,mem):
    return disk>43*GIB and run>5*GIB and mem>125000000
def resources():
    kib=int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])
    return (shutil.disk_usage(ROOT).free,shutil.disk_usage('/run').free,kib)
def proc(expected):
    pid,start,cmd=expected
    folder=Path('/proc')/str(pid)
    stat=(folder/'stat').read_text().split()
    if int(stat[21])!=start or stat[2] in ('Z','X'): return None
    if (folder/'cwd').resolve()!=ROOT or (folder/'cgroup').read_text().strip()!=CGROUP:return None
    if (folder/'cmdline').read_bytes().decode().strip('\0').split('\0')!=cmd:return None
    if pid==SELECT[0] and int(stat[3])!=PARENT[0]:return None
    return stat[2]
def current():
    try:
        if any((ROOT/f).exists() for f in ['launched','pair.exit','original/train.pid','tokens/train.pid']):return None
        return proc(PARENT) and proc(SELECT)
    except (ProcessLookupError,FileNotFoundError):return None
def log(state,values=None,**kwargs):
    print(json.dumps(dict(ts=datetime.now().astimezone().isoformat(),selector=SELECT[0],ticks=SELECT[1],
                          state=state,resources=values,**kwargs)),flush=True)
def run():
    if Path.cwd()!=ROOT or Path(__file__).resolve()!=ROOT/'capacity_guard.py':raise ValueError('wrong run')
    lock=open(ROOT/(TAG+'.lock'),'a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for name,h in [('start.sh','3b38c754a2e02db0b6c6a3343f794c071d1e294632cc071375e078c69c0db6fd'),
                   ('select_gpus.py','dd23d9e30dd3858acae27f53aea1e162812eeda4f7ece323a5c3dfc9d4c6cbd7')]:
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=h:raise ValueError(name)
    from select_gpus import snapshot
    if not current():
        log('no_matching_waiter')
        return
    fd=os.pidfd_open(SELECT[0])
    last=0
    while True:
        state=current()
        if not state:
            log('waiter_finished')
            return
        v=resources()
        ok=ready(*v)
        held=TOKEN.is_file()
        if state=='T' and not held:
            log('not_our_stop',v)
            return
        if not ok and state!='T':
            if not held:
                with TOKEN.open('x') as f:f.write(TAG+'\n')
            if current() in ('R','S','D'):
                signal.pidfd_send_signal(fd,signal.SIGSTOP)
                log('capacity_wait',v)
                last=0
            else:
                time.sleep(.5)
                continue
        elif ok and held:
            if TOKEN.read_text().strip()!=TAG:raise RuntimeError('hold ownership')
            if current()=='T':
                signal.pidfd_send_signal(fd,signal.SIGCONT)
                log('capacity_ready',v)
            TOKEN.unlink()
            last=0
        if time.monotonic()-last>=30:
            last=time.monotonic()
            idle=None
            if not ok:
                try:idle=sorted(snapshot('capacity'))
                except Exception as exc:log('snapshot_failed',v,reason=type(exc).__name__)
            log('resource_sample',v,ready=ok,idle=idle,child=current())
        time.sleep(1 if ok else 5)
if __name__=='__main__':
    if sys.argv[1:]==['--test']:
        v=[43*GIB+1,5*GIB+1,125000001]
        assert ready(*v)
        for i in range(3):
            bad=v.copy();bad[i]-=1
            assert not ready(*bad)
        assert not ready(22417358848,19291320320,108999772)
        print('capacity boundary checks passed')
    elif sys.argv[1:]==['--watch']:run()
    else:raise ValueError('expected --test or --watch')
