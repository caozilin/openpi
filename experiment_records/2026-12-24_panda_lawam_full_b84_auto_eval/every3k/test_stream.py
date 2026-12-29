import json,ast
from pathlib import Path
import numpy as np
old=Path('../../2026-12-24_panda_lawam_full_b84_25k')
def funcs(p,names,env):
    tree=ast.parse(p.read_text())
    tree.body=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in names]
    exec(compile(tree,str(p),'exec'),env)
    return env
quota=funcs(old/'panda_data.py',['quota'],{})['quota']
def load(p):
    return funcs(p,['batches','stream','chunks'],dict(quota=quota,np=np,H=8))['batches']
prior=load(old/'sampler.py')
current=load(Path('sampler.py'))
rows=json.loads(Path('episodes.json').read_text())
def identity(ids):
    return [[rows[i]['source'],rows[i]['path'],k] for i,k in ids]
starts=[0,3000,6000,9000,12000,15000,18000,21000,24000]
out={s:[] for s in starts}
for r in range(7):
    for worker in range(2):
        args=(rows,None,r,7,12,worker,2,False)
        original=prior(*args)
        for i in range(worker,25000,2):
            if i-worker in starts:
                candidate=current(*args,resume=i-worker)
            ref=next(original)
            assert next(candidate)==ref
            if i in starts:
                out[i].append(identity(ref))
assert out[0]==json.loads((old/'startup/first_batch.json').read_text())
Path('windows.json').write_text(json.dumps(out))
print('Matched 2100000 sample identities across seven ranks, two workers and all segment boundaries')
