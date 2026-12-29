from pathlib import Path
import csv, hashlib, json, os, time
import numpy as np
import pyarrow.parquet as pq
from openpi.shared import normalize, tasktol_real_dataset

run = Path(__file__).resolve().parent
data = json.loads((run/'datasets.json').read_bytes())
base = Path(data['dataset_root'])
frozen = (run/'files.json').read_bytes().strip()
assert hashlib.sha256(frozen).hexdigest() == data['source_id']
spec = json.loads(frozen)
names = ['tasktol_real_1228_19x20_nom','tasktol_real_1228_19x4_tol']
assert set(names)==set(spec)
tables=[]
for idx,name in enumerate(names):
    src=base/name
    meta=json.loads((src/'meta/info.json').read_bytes())
    tasktol_real_dataset.validate_export_info(meta)
    assert meta['trajectory_is_tolerance'] is bool(idx)
    assert {str(f.relative_to(src)) for f in src.rglob('*') if f.is_file()}==set(spec[name]['entries'])
    for file,(digest,n) in spec[name]['entries'].items():
        path=src/file
        assert path.resolve()==path and path.stat().st_size==n and hashlib.sha256(path.read_bytes()).hexdigest()==digest
    with (src/'meta/source_episodes.csv').open() as g:
        tables.append(list(csv.DictReader(g)))
    print('verified',name,len(tables[-1]),meta['total_frames'])
replay = {int(t['nominal_episode_index']):t for t in tables[1]}
assert len(replay)==76 and len(tables[0])==380
def read(k,row):
    i=int(row['episode_index'])
    cols=['state','actions','rotation_tolerance','trajectory_is_tolerance','nominal_episode_index','nominal_frame_index','effective_phase','semantic_subtask_index','source_task_index','original_nominal_pose']
    src=base/names[k]/f'data/chunk-000/episode_{i:06d}.parquet'
    tab={x:np.asarray(y) for x,y in pq.read_table(src,columns=cols).to_pydict().items()}
    assert np.all(tab['trajectory_is_tolerance']==k) and np.all(tab['nominal_episode_index']==int(row['nominal_episode_index']))
    assert len(tab['state'])==int(row['frames']) and all(np.isfinite(x).all() for x in tab.values())
    return tab
def windows(a):
    return a[np.minimum(np.arange(len(a))[:,None]+np.arange(16),len(a)-1)]
rows=[]
states=[[],[]]
actions=[[],[]]
for i,row in enumerate(tables[0]):
    assert i==int(row['nominal_episode_index'])==int(row['episode_index'])
    nom=read(0,row)
    pick=replay.get(i)
    other=read(1,pick) if pick else nom
    if pick:
        assert all(row[k]==pick[k] for k in ['frames','prompt','id'])
        for key in ('actions','rotation_tolerance','nominal_frame_index','effective_phase','semantic_subtask_index','source_task_index','original_nominal_pose'):
            assert np.array_equal(nom[key],other[key]),(key,i)
    a=windows(nom['actions'])
    actions[0].append(a)
    actions[1].append(np.concatenate([a,windows(other['rotation_tolerance'])],axis=-1))
    states[0].append(nom['state'])
    states[1].append(other['state'])
    rows.append(dict(id=row['id'],nom=i,replay=int(pick['episode_index']) if pick else None,nom_start=int(row['start']),src_start=int((pick or row)['start']),n=int(row['frames']),prompt=row['prompt']))
assert sum(r['n'] for r in rows if r['replay'] is not None)==14075
assert sum(r['n'] for r in rows)==67689
for task in {r['id'].split('/')[0] for r in rows}:
    subset=[r for r in rows if r['id'].split('/')[0]==task]
    assert len(subset)==20 and sum(r['replay'] is not None for r in subset)==4
(run/'pairing.json').write_text(json.dumps(rows,indent=1))
for i,variant in enumerate(['original','tokens']):
    stats={}
    for k,v in [('state',states[i]),('actions',actions[i])]:
        s=normalize.RunningStats()
        x=np.concatenate(v)
        assert len(x)==67689 and x.shape[-1]==(13 if k=='actions' and i else 7)
        s.update(x)
        out=stats[k]=s.get_statistics()
        assert all(np.isfinite(y).all() for y in (out.mean,out.std,out.q01,out.q99))
        print(variant,k,x.shape,'q01',out.q01,'q99',out.q99)
    normalize.save(run/variant/'normalization'/'caozilin'/names[0],stats)
print('verified all 468 files, 380 trajectories, 76 matched real replays, H16')
