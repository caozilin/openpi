"""Re-verify the original 1,600 resets and submitted expert video after fixing path variable shadowing."""
from pathlib import Path
import sys,gzip,json
out=Path(__file__).resolve().parent
root=out.parent
sys.path.insert(0,str(root/'screen_v2'))
import sequence as s
s.verify()
assert (out/'check.exit').read_text().strip()=='1'
log=(out/'check.log').read_text()+(out/'probe_two.log').read_text()
assert "AttributeError: 'dict' object has no attribute 'name'" in log
rows=[q.split()[2:] for q in log.splitlines() if q.startswith('reset verified ')]
assert sorted(int(i) for i,a,b in rows)==list(range(1600))
for i,t,seed in rows:
    c=s.p['cases'][int(i)]
    assert c['task']==t and c['seed']==int(seed)
k=40
c=s.p['cases'][k]
ref=s.read(root/'recorded_ema'/('%04d_1.json'%c['episode']))
row=s.submitted(out,k,-1,'expert')
assert row['success'] and row['turns']==len(ref['turns']) and row['frames']==ref['summary']['ticks']
with gzip.open(out/row['file']) as h: trace=json.load(h)
for a,b in zip(ref['turns'],trace['turns'],strict=True):
    assert a['state']==b['state'] and a['frame']==b['start'] and a['next_frame']==b['end']
    assert a['assistant']['think']==b['response']['text']
s.commit(out/'verified.json',dict(expert_replay=row,reset_checks=1600,protocol_sha256=s.sha(root/'screen/protocol.json')))
print('Verified original 1600 resets, 1 expert rollout, 0 repeated',row)
