"""Archive exact inference arrays, reusing only byte-identical leaves of the verified pi05_base."""
import argparse
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

import ml_dtypes
import numpy as np
from flax import traverse_util
import orbax.checkpoint as ocp
from openpi.models import model

HERE = Path(__file__).resolve().parent
GIB = 1024**3

def load(path):
    return traverse_util.flatten_dict(model.restore_params(path,restore_type=np.ndarray))


def digest(a):
    return hashlib.sha256(memoryview(a.view(np.uint8))).hexdigest()


def pack(target, base, folder, reserve):
    manifest=[]
    with (folder/'changed.bin').open('xb') as f:
        for key,a in sorted(target.items()):
            a=np.ascontiguousarray(a)
            h=digest(a)
            ref=base.get(key)
            same=ref is not None and ref.shape==a.shape and digest(np.ascontiguousarray(ref,dtype=a.dtype))==h
            manifest.append(dict(key=list(key),shape=list(a.shape),dtype=a.dtype.name,sha256=h,shared=same))
            if not same:
                if shutil.disk_usage(folder).free < reserve+a.nbytes:
                    raise RuntimeError('insufficient space for inference archive')
                f.write(memoryview(a.view(np.uint8)))
        f.flush()
        os.fsync(f.fileno())
    (folder/'leaves.json').write_text(json.dumps(manifest,indent=1))
    return manifest


def unpack(base,folder,verify_only=False):
    records=json.loads((folder/'leaves.json').read_bytes())
    arrays={}
    with (folder/'changed.bin').open('rb') as stream:
        for row in records:
            key=tuple(row['key'])
            dt=np.dtype(row['dtype'])
            if row['shared']:
                arr=np.ascontiguousarray(base[key],dtype=dt)
            else:
                arr=np.fromfile(stream,dtype=dt,count=int(np.prod(row['shape']))).reshape(row['shape'])
            assert list(arr.shape)==row['shape'] and digest(arr)==row['sha256'],key
            if not verify_only:arrays[key]=arr
        assert not stream.read(1)
    return arrays


def restore(folder,base_dir,destination):
    assert not destination.exists()
    arrays=unpack(load(base_dir),folder)
    destination.mkdir(parents=True)
    params=traverse_util.unflatten_dict({key+('value',):v for key,v in arrays.items()})
    with ocp.PyTreeCheckpointer() as ck:
        ck.save(destination/'params',ocp.args.PyTreeSave({'params':params}))
    shutil.copytree(folder/'assets',destination/'assets')
    check=load(destination/'params')
    assert arrays.keys()==check.keys() and all(digest(v)==digest(np.ascontiguousarray(check[k])) for k,v in arrays.items())
    print('Restored and verified',len(check),'arrays')


def archive(source, dest, base_path, step, reserve):
    assert json.loads((source/'assets/ttc.json').read_bytes())['completed_step']==step
    target=load(source/'params')
    base=load(base_path)
    assert all(((k, 'kernel') in target) == (HERE.name=='tokens') for k in ('tolerance_in_proj','tolerance_out_proj'))
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix='.building-') as tmp:
        folder=Path(tmp)/'weights'
        folder.mkdir()
        manifest=pack(target,base,folder,reserve)
        assert len(manifest)==len(target) and any(r['shared'] for r in manifest)
        unpack(base,folder,verify_only=True)
        shutil.copytree(source/'assets',folder/'assets')
        shutil.copy(HERE/'effective-config.json',folder)
        shutil.copy(base_path.parent/'base.sha256',folder)
        info=dict(step=step,leaves=len(manifest),shared=sum(r['shared'] for r in manifest),
                  bytes=(folder/'changed.bin').stat().st_size,verified=True,base=str(base_path))
        (folder/'receipt.json').write_text(json.dumps(info,indent=2))
        folder.rename(dest)
        print(time.ctime(),info,flush=True)


def test():
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        base={('a','k'):np.arange(6,dtype='float32').reshape(2,3),('b','k'):np.eye(2)}
        target={('a','k'):base[('a','k')].astype('bfloat16'),('b','k'):np.eye(2)*3,('c','k'):np.ones(1,dtype='float32')}
        rows=pack(target,base,p,0)
        assert [r['shared'] for r in rows]==[True,False,False]
        (p/'assets').mkdir()
        with ocp.PyTreeCheckpointer() as ck:
            ck.save(p/'base',ocp.args.PyTreeSave({'params':traverse_util.unflatten_dict(base)}))
        restore(p,p/'base',p/'reconstructed')
        for key,arr in load(p/'reconstructed/params').items(): np.testing.assert_array_equal(arr,target[key])
        with (p/'changed.bin').open('r+b') as fd: fd.write(b'\x01')
        try:unpack(base,p)
        except AssertionError: print('corruption rejected')
        else: raise AssertionError('missed corrupted data')


if __name__=='__main__':
    import sys
    if sys.argv[1]=='test': test()
    elif sys.argv[1]=='restore': restore(*(Path(v).resolve() for v in sys.argv[2:]))
    else:
        kind,st=sys.argv[1:]
        assert kind in ('tokens','original') and int(st) in (9000,12000,15000)
        HERE=HERE/kind
        cfg=json.loads((HERE/'effective-config.json').read_text())
        folder=HERE/'weights'/st
        folder.parent.mkdir(exist_ok=True)
        if not folder.exists():
            archive(Path(cfg['checkpoint'])/st,folder,Path(cfg['base_weights']),int(st),4*GIB)
        else:
            assert json.loads((folder/'receipt.json').read_text())['step']==int(st)
            unpack(load(Path(cfg['base_weights'])),folder,verify_only=True)
