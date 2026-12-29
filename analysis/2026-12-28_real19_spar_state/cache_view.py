"""Publish the job's generated image cache at its original training path, backed by a private tmpfs."""
from pathlib import Path
import time,subprocess as sp,os,shutil,hashlib,fcntl,json
run=Path('/root/czl/runs/real19_pair_ttc_20261228/spar')
os.chdir(run)
os.umask(0o077)
lock=open('cache_view.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def require(cond):
    if not cond:raise RuntimeError('cache precondition failed')
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def checked(directory):
    require({f.name for f in directory.iterdir()}==set(manifest))
    for name,digest in manifest.items():
        f=directory/name
        require(f.is_file() and not f.is_symlink() and sha(f)==digest)
def stage_ready():
    return (run/'verified').is_file() and (run/'stage').read_text().strip().endswith('WAITING_FOR_PI05') and not (run/'train.pid').exists() and not (run.parent/'launched').exists()
require(run.resolve()==run and stage_ready())
require(sha(run/'data.sha256')=='bb1efc527c6dc83186dbd73d5c645c43e302ea4330947d858bca6b82d0fcfa7f')
manifest={Path(f).name:h for h,f in (x.split() for x in (run/'data.sha256').read_text().splitlines())}
require(set(manifest)=={f'episode_{i:06d}.parquet' for i in range(380)})
cache=run/'state_view/data/chunk-000'
old=run/'state_view/data/.upload_1228_verified'
require(not old.exists() and not cache.is_mount() and not cache.is_symlink() and cache.resolve()==cache)
before=shutil.disk_usage(run).free
require(int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])>190*1024**2)
checked(cache)
require(sum(f.stat().st_size for f in cache.iterdir())==2426044270)
require(stage_ready())
print(time.ctime(),'all staged files verified',before,flush=True)
cache.rename(old)
mounted=False
try:
    cache.mkdir(mode=0o700)
    sp.run(['mount','-t','tmpfs','-o','size=3G,mode=0700,nodev,nosuid,noexec','tmpfs',str(cache)],check=True)
    mounted=True
    require(cache.is_mount())
    for name in manifest:shutil.copyfile(old/name,cache/name)
    checked(cache)
    sp.run(['sha256sum','--quiet','-c','data.sha256'],check=True)
    sp.run(['sha256sum','--quiet','-c','core.sha256'],check=True)
    require(cache.is_mount())
except BaseException:
    if mounted:sp.run(['umount',str(cache)],check=True)
    if cache.is_dir():cache.rmdir()
    old.rename(cache)
    raise
# Retire just this upload's redundant staging files after the local source and live cache are verified.
for name,digest in manifest.items():
    f=old/name
    require(f.is_file() and not f.is_symlink() and sha(f)==digest and sha(cache/name)==digest)
    f.unlink()
old.rmdir()
info=dict(files=len(manifest),bytes=2426044270,source_manifest=sha(run/'data.sha256'),path=str(cache),
          before=before,after=shutil.disk_usage(run).free,verified=True,storage='private tmpfs',timestamp=time.time())
(run/'cache_receipt.json').write_text(json.dumps(info,indent=2))
print(time.ctime(),info,flush=True)
