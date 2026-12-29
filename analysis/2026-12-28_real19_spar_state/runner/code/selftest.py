import tempfile,hashlib,torch,os,sys
from pathlib import Path
from pack import BLOCK,Export,restore,sha
import restart,json
def run():
    with tempfile.TemporaryDirectory() as folder:
        p=Path(folder);base=p/'base';arc=p/'arc'
        a=os.urandom(BLOCK+34);b=os.urandom(BLOCK+34)
        base.write_bytes(a)
        fd=Export(base,arc)
        for j in range(0,len(b),65537):
            assert fd.tell()==j
            fd.write(b[j:j+65537])
        h=fd.close()
        assert h==hashlib.sha256(b).hexdigest()
        receipt=p/'receipt'
        restart.atomic(receipt,dict(roundtrip_verified=True,archive_sha256=sha(arc),base_sha256=sha(base),checkpoint_sha256=h))
        restore(receipt,base,arc,p/'model')
        assert (p/'model').read_bytes()==b
        print('Verified streamed model restore across unaligned chunks and partial last block.',flush=True)
        x=[('a',torch.randn(1025,4096)),('b',torch.randn(3,3))]
        path=p/'restart.zst'
        result=restart.save(path,dict(step=100),x)
        y=[(k,torch.zeros_like(t)) for k,t in x]
        restart.load(path,result,iter(y))
        assert all(torch.equal(t,v) for (_,t),(_,v) in zip(x,y))
        bad=dict(result,raw_sha256='invalid')
        try:restart.load(path,bad,None)
        except AssertionError:pass
        else:raise AssertionError('corruption missed')
        print('Verified FP32 exact restart and hash rejection.',flush=True)
if __name__=='__main__':run()
