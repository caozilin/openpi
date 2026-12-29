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

class Export:
    """Write the established V6 format directly, without a second 17.53 GiB file."""
    def __init__(self,base,path):
        self.base=base
        self.path=path
        self.ref=base.open('rb')
        self.fd=path.open('xb')
        self.enc=sp.Popen(['zstd','-q','-T6','-4','-c'],stdin=sp.PIPE,stdout=self.fd)
        self.hash=hashlib.sha256()
        self.pending=bytearray()
    def tell(self):
        return self.ref.tell()+len(self.pending)
    def write(self,raw):
        data=memoryview(raw).cast('B')
        self.hash.update(data)
        while data:
            k=min(BLOCK-len(self.pending),len(data))
            self.pending.extend(data[:k])
            data=data[k:]
            if len(self.pending)==BLOCK:self.flush()
    def flush(self):
        if not self.pending:return
        if shutil.disk_usage(self.path.parent).free<2*2**30:raise RuntimeError('storage reserve')
        a=self.ref.read(len(self.pending))
        assert len(a)==len(self.pending) and len(a)%2==0
        d=np.subtract(np.frombuffer(self.pending,'<u2'),np.frombuffer(a,'<u2'),dtype='<u2')
        encoded=((d<<1) ^ (d.view('<i2')>>15).view('<u2'))
        self.enc.stdin.write(encoded.astype(np.uint8).tobytes())
        self.enc.stdin.write((encoded>>8).astype(np.uint8).tobytes())
        self.pending.clear()
    def close(self):
        self.flush()
        assert self.ref.tell()==self.base.stat().st_size
        self.ref.close()
        self.enc.stdin.close()
        assert self.enc.wait()==0
        self.fd.flush();os.fsync(self.fd.fileno());self.fd.close()
        unpack(self.base,self.path,self.hash.hexdigest())
        return self.hash.hexdigest()

def restore(receipt,base,archive,path):
    info=json.loads(Path(receipt).read_bytes())
    assert info['roundtrip_verified'] and sha(base)==info['base_sha256'] and sha(archive)==info['archive_sha256']
    unpack(Path(base),Path(archive),info['checkpoint_sha256'],Path(path))
if __name__=='__main__':
    assert sys.argv[1]=='restore'
    restore(*sys.argv[2:])
