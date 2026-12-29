import json
from pathlib import Path
from panda_data import episode,sample,quota
from sampler import PandaWindows
rows,stats=[json.loads(Path(f+'.json').read_text()) for f in ('episodes','stats')]
sources=[0,0]
for r in rows:
    data=episode(r,stats)
    x=sample(r,data,r['frames']-8)
    assert x['bounds'].shape==(8,6) and x['action'].shape==(8,7)
    sources[r['source']]+=len(data[2])
assert sources==[53614,14075]
total=sum(quota(i,r,7,12) for i in range(25000) for r in range(7))
assert total==693000
print(len(rows),sources,total,flush=True)
for r in range(7):
    batch=next(iter(PandaWindows(Path('.'),r,7,12)))
    assert len(batch)==12 and sum(s['source'] for s in batch)==quota(0,r,7,12)
    print(r,len(batch),sum(s['source'] for s in batch),batch[0]['primary_videos'].shape,flush=True)
