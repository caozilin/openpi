import hashlib,json,os
from pathlib import Path

R=Path(__file__).resolve().parent
T=Path('/home/czl/runs/panda_lawam_full_b84_25k_1224')
BASE=Path('/mnt/SharedData/czl/raw/panda_16x50_mix20_phase_end_fps_20261221')
TRAIN_SHA='67abe29330923cca48bf3934528fa44e474f9caa7983748991cc46d93b6d77b5'
def read(p):
    return json.loads(p.read_bytes())

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(8<<20),b""):
            h.update(b)
    return h.hexdigest()

def commit(p,x):
    if p.exists():
        assert read(p)==x, str(p)
        return
    temp=p.with_name(p.name+'.tmp.'+str(os.getpid()))
    temp.write_text(json.dumps(x,allow_nan=False,sort_keys=True,indent=2))
    os.link(temp,p)
    temp.unlink()

def tasks(phase,plan,selected):
    if phase=='final':
        assert selected in plan['candidates']
        return [(selected,g) for g in ['random','dataset','preset']]
    step=int(phase)
    assert step in plan['steps']
    return [(step,g) for g in ('mini_dataset','mini_random')]

def winner(scores):
    assert set(scores)=={18000,21000,24000,25000}
    assert all(len(v)==40 and all(type(x) is bool for x in v) for v in scores.values())
    return max(scores,key=lambda k:(sum(scores[k]),k))

def root(group,step):
    return R/'episodes'/('dataset' if group=='mini_dataset' else group)/str(step)

def checkpoint(step):
    return (T if step==3000 else R)/'outputs'/f'step_{step:05d}'

