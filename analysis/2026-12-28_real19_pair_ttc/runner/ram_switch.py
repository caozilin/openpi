"""One-time migration of our idle pre-training waiters to bounded services."""
import datetime, os, json, sys, subprocess as sp, time, shutil, fcntl
from pathlib import Path
from ram_policy import ROOT, LIMITS, MOUNTS, require, emit
import capacity_guard as former
def cmd(*args):return sp.check_output(args,text=True).strip()
def service(k):return 'czl-real19-'+k+'-1228.service'
def check(name,pid,ticks,argv,wd):
    unit=service(name)
    require(cmd('systemctl','show','-p','MainPID','--value',unit)==str(pid),name)
    p=Path('/proc')/str(pid)
    require(int((p/'stat').read_text().split()[21])==ticks and (p/'cwd').resolve()==wd,'wrong process')
    require((p/'cmdline').read_bytes().decode().strip('\0').split('\0')==argv,'wrong command')
    require((p/'cgroup').read_text().strip()=='0::/system.slice/'+unit,'wrong unit')
def guard():
    require(Path.cwd()==ROOT and Path(__file__).resolve()==ROOT/'ram_switch.py','wrong run')
    for name in ['ram','inputs','run','code']:cmd('sha256sum','--quiet','-c',name+'.sha256')
    require('RAM_PROBE_OK' in Path('ram_probe.log').read_text(),'need CPU probe')
    require(former.current()=='T' and former.TOKEN.read_text().strip()==former.TAG,'not paused by capacity guard')
    check('pair',*former.PARENT,ROOT)
    check('pair-capacity',1879309,62277883,['/usr/bin/python3','-B','capacity_guard.py','--watch'],ROOT)
    check('spar',1462066,61830422,['/bin/bash','spar/queue.sh'],ROOT/'spar')
    require(Path('spar/stage').read_text().strip().endswith('WAITING_FOR_PI05'),'SPAR not waiting')
    for d in ('original','tokens','spar'):
        for n in ['metrics.jsonl','train.pid','train.exit','train.log','preflight.log','queue.exit']:
            require(not (ROOT/d/n).exists(),'training already started')
    for n in ['launched','pair.exit','ram-switched','ram-previous']:
        require(not (ROOT/n).exists(),'already switched or training')
    for kind in LIMITS:
        require(cmd('systemctl','show','-p','LoadState','--value',service(kind+'-ram'))=='not-found','new service exists')
        for d in MOUNTS[kind]:require(not (ROOT/d).exists(),'storage already used')
    emit('waiter_identity_ok')
def options(kind,name):
    suffix='-probe' if name=='probe' else ''
    return ['systemd-run','--unit='+service(kind+'-ram'+suffix),'--working-directory='+str(ROOT),
        '--property=MemoryAccounting=yes','--property=MemoryMax='+str(LIMITS[kind][1])+'G',
        '--property=MemorySwapMax=0','--property=UMask=0077']
def probe():
    for kind in LIMITS:
        # Test the actual cgroup ceilings. Do not allocate model memory or use a GPU.
        sp.run(options(kind,'probe')+['--wait','--pipe','--collect','/usr/bin/python3','-B','-c',
          'from ram_policy import *; s=sample(); print(s); require(s["limit"]=='+str(LIMITS[kind][1])+'*G,"missing cap")'],check=True)
def start(kind):
    log='ram_'+kind+'.log'
    sp.run(options(kind,'run')+['--property=StandardOutput=append:'+str(ROOT/log),'--property=StandardError=inherit',
        '/bin/bash','ram_'+kind+'.sh'],check=True)
def main():
    os.umask(0o077)
    with open('ram-switch.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard()
        probe()
        if sys.argv[1:]!=['--apply']:return
        guard()
        previous=Path('ram-previous')
        previous.mkdir()
        shutil.copyfile('spar/stage',previous/'spar-stage')
        sp.run(['systemctl','stop',service('pair-capacity')],check=True)
        require(former.current()=='T' and former.TOKEN.read_text().strip()==former.TAG,'no longer stopped')
        # Stop only our idle services. The sleeping selector has never started a trainer.
        sp.run(['systemctl','stop',service('pair'),service('spar')],check=True)
        require(not Path('launched').exists() and not Path('spar/train.pid').exists(),'unexpected launch')
        for f in ['pair.exit','spar/queue.exit',former.TOKEN.name]:
            if Path(f).exists():Path(f).rename(previous/Path(f).name)
        emit('previous_waiters_retired')
        start('spar')
        start('pair')
        Path('ram-switched').write_text(datetime.datetime.now().astimezone().isoformat()+'\n')
        emit('bounded_services_created')
if __name__=='__main__':main()
