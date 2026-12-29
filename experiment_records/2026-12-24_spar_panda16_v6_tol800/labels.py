"""Freeze just the local 1221 labels and layout metadata, paired against V5 trajectories."""
from pathlib import Path
from collections import Counter
import json,hashlib,math,tarfile,random
src=Path(__file__).resolve().parent
repo=src.parents[1]
data=repo.parent/'franka_mujoco/datasets/panda_16x50_mix20_phase_end_fps_20261221'
a=repo/'analysis'/src.name
out=a/'runner'
old=a.parent/'2026-12-24_panda16_spar_cubic_1000'
read=lambda f:json.loads(f.read_bytes())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def save(f,d):f.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
manifest=read(data/'dataset_manifest.json')
sel=read(data/'seed_selection.json')
assert manifest['status']=='verified' and sha(data/'seed_selection.json')==manifest['seed_selection_sha256']
assert sha(old/'targets.json')=='e7e096572e92d6dc2e3e67882e3178fd6dd9d4a9057b76fd58b07fe0b8b01938'
files=[data/'dataset_manifest.json',data/'seed_selection.json']
def labels(name):
    fs=sorted((data/name).rglob('tolerance_labels.json'))
    files.extend(fs)
    return {(f.parts[-3],int(f.parent.name.split('_')[-1])):f for f in fs}
n,t=labels('nominal'),labels('tolerance')
assert len(n)==800 and len(t)==160
tasks=sorted(sel['tasks'])
assert set(t)=={(name,s) for name in tasks for s in sel['tasks'][name]['selected_seeds']}
assert len(tasks)==16 and all(len(sel['tasks'][k]['selected_seeds'])==10 for k in tasks)
indices=read(old/'targets.json')
c=Counter()
rng=random.Random(42)
splits={}
for name in tasks:
    q=sel['tasks'][name]['selected_seeds']
    assert q==manifest['tasks'][name]['selected_seeds']
    pool=sorted(set(range(50))-set(q))
    splits[name]=dict(tolerance=q,nominal=pool,nominal_screen=rng.sample(pool,10))
for i,e in enumerate(indices):
    key=e['task'],e['seed']
    assert e['episode']==i and e['source']==0
    f=n[key];d=read(f);src0=d['source']
    assert d['trajectory_sha256']==e['digest'] and src0['annotation_date']=='2026-12-24'
    assert d['units']=='rad' and d['reference']=='realtime_nominal'
    assert d['order']==[ax+'_'+sg for ax in ('rx','ry','rz') for sg in ('negative','positive')]
    lab,=d['subtasks']
    assert lab['subtask_index']==0
    for k in ('pregrasp','postgrasp'):
        assert len(lab[k])==6 and all(0<=z<=math.pi/6+1e-12 for z in lab[k])
    if key in t:
        paired=read(t[key])
        assert paired['source']['nominal_label_sha256']==sha(f)
        assert paired['subtasks']==d['subtasks'] and paired['source']['scale']==1.
    e['source']=int(key in t)
    e['label_path']=str(f.relative_to(data))
    e['label_sha256']=sha(f)
    e['bounds']={k:lab[k] for k in ('pregrasp','postgrasp')}
    c[src0['stage4_status']]+=1
    for j,g in enumerate(e['goals']):
        phase=g['phase']
        if phase in ('release','grasp'):
            key2={'release':'pregrasp','grasp':'postgrasp'}[phase]
            phase=key2 if any(u['phase']==key2 for u in e['goals'][j:]) else 'strict'
        g['label_phase']=phase
assert len(indices)==800 and len(files)==962
hashes={str(f.relative_to(data)):sha(f) for f in files}
assert all(hashes[e['label_path']]==e['label_sha256'] for e in indices)
with tarfile.open(a/'labels.tar.gz','w:gz') as tar:
    for f in files:tar.add(f,arcname=str(f.relative_to(data)),recursive=False)
assert hashes=={str(f.relative_to(data)):sha(f) for f in files}
(out/'labels.sha256').write_text(''.join(f'{h}  {k}\n' for k,h in hashes.items()))
save(out/'splits.json',splits)
(out/'targets.json').write_text(json.dumps(indices,separators=(',',':'),allow_nan=False))
info=dict(source=str(data),original_targets_sha256=sha(old/'targets.json'),labels_800=c,paired_verified=160,
          files=len(hashes),manifest_sha256=sha(out/'labels.sha256'),archive_sha256=sha(a/'labels.tar.gz'),
          targets_sha256=sha(out/'targets.json'),splits_sha256=sha(out/'splits.json'))
save(out/'source.json',info)
print(info)
