"""Preflight on the frozen rollout path. Replay one recorded expert and verify both RGB tensors. No trained model."""
from pathlib import Path
import sys,json,gzip,io,hashlib,base64
from concurrent.futures import ProcessPoolExecutor
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base/'screen'))
import rollout as r, sequence as s
out=base/'check'
def reset(i):
    r.one(i,0,0,out,'reset',None)
    return i
def main():
    s.verify()
    with ProcessPoolExecutor(8) as pool:
        assert list(pool.map(reset,range(1600)))==list(range(1600))
    k=40
    c=r.p['cases'][k]
    ref=s.read(base/'recorded_ema'/('%04d_1.json'%c['episode']))
    assert ref['summary']['ok']
    class Replay:
        n=0
        def open(self,request,timeout):
            data=json.loads(request.data)
            if request.full_url.endswith('/close'):return io.BytesIO(b'{}')
            t=ref['turns'][self.n]
            assert data['turn_index']==self.n and t['state']==data['state']
            assert t['rgb']==[hashlib.sha256(base64.b64decode(z)).hexdigest() for z in data['images']]
            self.n+=1
            return io.BytesIO(json.dumps(dict(checkpoint_step=-1,prompt_schema=r.PROMPT_SCHEMA_VERSION,text=t['assistant']['think'])).encode())
    replay=Replay()
    r.http=replay
    r.one(k,-1,0,out,'expert_interface_check','expert')
    row=s.submitted(out,k,-1,'expert')
    assert row['success'] and row['turns']==replay.n==len(ref['turns'])
    assert row['frames']==ref['summary']['ticks']
    s.save(out/'verified.json',dict(expert_replay=row,reset_checks=1600,protocol_sha256=s.sha(base/'screen/protocol.json')))
    print('Verified 1600 resets and exact recorded replay',row)
if __name__=='__main__':main()
