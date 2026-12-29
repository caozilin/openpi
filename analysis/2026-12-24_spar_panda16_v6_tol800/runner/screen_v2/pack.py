"""Lossless byte-plane deltas between two identically laid out safetensors files, with round-trip SHA."""
from pathlib import Path
import sys,shutil,os,subprocess as sp,json,hashlib
import numpy as np
BLOCK=16*1024**2
def sha(path):
    return sp.check_output(['openssl','dgst','-sha256',str(path)],text=True).split()[-1]
def compress(base,model,target):
    assert base.stat().st_size==model.stat().st_size
    with base.open('rb') as f,model.open('rb') as g,target.open('xb') as out:
        with sp.Popen(['zstd','-q','-T8','-4','-c'],stdin=sp.PIPE,stdout=out) as proc:
            while a:=f.read(BLOCK):
                b=g.read(len(a))
                assert len(b)==len(a) and len(b)%2==0
                d=np.subtract(np.frombuffer(b,'<u2'),np.frombuffer(a,'<u2'),dtype='<u2')
                encoded=((d<<1) ^ (d.view('<i2')>>15).view('<u2'))
                proc.stdin.write(encoded.astype(np.uint8).tobytes())
                proc.stdin.write((encoded>>8).astype(np.uint8).tobytes())
            proc.stdin.close()
            assert proc.wait()==0
def unpack(base,archive,expected,dst=None):
    # Stream a reconstruction into SHA-256. Only write a file on explicit restore.
    with base.open('rb') as f,sp.Popen(['zstd','-q','-dc',str(archive)],stdout=sp.PIPE) as dec:
        if dst is not None:out=dst.open('xb')
        dig=hashlib.sha256()
        while a:=f.read(BLOCK):
            count=len(a)//2
            lo=dec.stdout.read(count);hi=dec.stdout.read(count)
            assert len(lo)==len(hi)==count
            v=np.frombuffer(lo,'u1').astype('<u2') | (np.frombuffer(hi,'u1').astype('<u2')<<8)
            delta=(v>>1) ^ np.negative(v & 1,dtype='<u2')
            b=np.add(np.frombuffer(a,'<u2'),delta,dtype='<u2')
            dig.update(b)
            if dst is not None:out.write(b)
        assert not dec.stdout.read(1) and dec.wait()==0
        if dst is not None:out.close()
        assert dig.hexdigest()==expected,(expected,dig.hexdigest())
def screen_before_archive(root,step,expected,cfg):
    summary=json.loads((root/f'eval/step_{step}/summary.json').read_bytes())
    assert summary['step']==step and summary['checkpoint_sha256']==expected
    assert summary['protocol_sha256']==sha(root/'screen/protocol.json')==cfg['protocol_sha256']
    assert summary['tolerance_mode']=='policy-predicted' and summary['ema_alpha']==.25 and summary['predict_tolerance']
    cases=json.loads((root/'screen/protocol.json').read_bytes())['cases'][:120]
    assert [c['index'] for c in summary['cases']]==list(range(120))
    assert all((u['task'],u['seed'])==(v['task'],v['seed']) for u,v in zip(summary['cases'],cases,strict=True))
    for j,k in enumerate(('nominal','tolerance','random')):
        assert summary['scores'][k]==sum(c['success'] for c in summary['cases'][40*j:40*(j+1)])

def main(step):
    root=Path(__file__).resolve().parents[1]
    cfg=json.loads((root/'training_request.json').read_bytes())
    extra=Path(cfg['extra_storage'])
    assert root==Path('/dev/shm/czl/spar_panda16_v6_tol800_20261224') and step in range(100,801,100)
    assert (root/f'train_{step}.ok').is_file()
    model=root/f'ckpt_{step}/model.safetensors'
    assert model.is_file() and not model.is_symlink()
    base=Path(cfg['base_local_path'])/'model.safetensors'
    receipt=json.loads((root/f'receipt_{step}.json').read_bytes())
    expected=receipt['checkpoint_sha256']
    assert receipt['step']==step and receipt['mode']=='full' and sha(model)==expected
    screen_before_archive(root,step,expected,cfg)
    # The deployment file is still present while choosing a volume for the archive.
    space={root:shutil.disk_usage(root).free-6*2**30,extra:shutil.disk_usage(extra).free-2*2**30}
    directory=max(space,key=space.get)/'archives'
    directory.mkdir(exist_ok=True)
    path=directory/f'step_{step:04}.delta.zst'
    if not path.exists():
        tmp=directory/f'{step}_{os.getpid()}.pending'
        compress(base,model,tmp)
        unpack(base,tmp,expected)
        tmp.rename(path)
    else:unpack(base,path,expected)
    record=dict(step=step,archive=str(path),bytes=path.stat().st_size,archive_sha256=sha(path),checkpoint_sha256=expected,
        base_sha256=cfg['base_safetensors_sha256'],block_bytes=BLOCK,roundtrip_verified=True)
    out=root/f'archived_{step}.json'
    pending=out.with_suffix('.pending');pending.write_text(json.dumps(record,indent=2)+'\n');pending.replace(out)
    print(record,flush=True)
    assert json.loads(out.read_bytes())==record and record['roundtrip_verified']
    model.unlink()
if __name__=='__main__':
    if sys.argv[1]=='restore':
        _,_,receipt,base,archive,path=sys.argv
        info=json.loads(Path(receipt).read_bytes())
        assert sha(base)==info['base_sha256'] and sha(archive)==info['archive_sha256']
        unpack(Path(base),Path(archive),info['checkpoint_sha256'],Path(path))
    else:main(int(sys.argv[1]))
