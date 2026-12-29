from pathlib import Path
import json
from collections import Counter
here=Path(__file__).resolve().parent
base=here.parents[1]
data=base/'data/lerobot/caozilin'
names=['tasktol_real_1228_19x20_nom','tasktol_real_1228_19x4_tol']
def read(p):
    return json.loads(p.read_bytes())
def save(k,v):
    (here/(k+'.json')).write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
nom,tol=[read(data/n/'meta/tasktol_conversion.json')['episodes'] for n in names]
pairs={r['nominal_episode_index']:r for r in tol}
assert len(pairs)==len(tol)==76
rows=[]
for i,n in enumerate(nom):
    e=pairs.get(i,n)
    s=int(i in pairs)
    assert e['nominal_episode_index']==i==n['episode_index']
    assert all(e[k]==n[k] for k in ('frames','id','label_sha256','prompt'))
    path=names[s]+'/data/chunk-000/episode_%06d.parquet'%e['episode_index']
    rows.append(dict(path=path,source=s,frames=e['frames'],lang=e['prompt'],task=e['id'].split('/')[0],id=e['id'],nominal_index=i))
tasks=sorted({r['task'] for r in rows})
assert len(tasks)==19
for s in (0,1):
    assert Counter(r['task'] for r in rows if r['source']==s)=={k:[16,4][s] for k in tasks}
budget=read(base/'analysis/2026-12-28_real19_3090_upload/h8_budget.json')
assert [sum(r['frames']-7 for r in rows if r['source']==s) for s in [0,1]]==budget['valid_windows']==[51486,13543]
save('episodes',rows)
save('stats',dict(q01=budget['q01'],q99=budget['q99'],fps=10,horizon=8,units='m,rad,gripper',gripper_unscaled=True))
# Choose one deterministic episode per source and task. Probe early, middle, late.
probes=[i for t in tasks for s in [0,1] for i in [next(j for j,r in enumerate(rows) if r['task']==t and r['source']==s)]]
save('probes',probes)
c=read(here.parent/'2026-12-24_panda_lawam_full_b84_25k/config.json')
c['base_trainable_parameters']=c.pop('trainable_parameters')
c.update(dataset=names,training_time_rtc=True,output_tolerance=True,action_target='actions',
         tolerance_target='rotation_tolerance',tolerance_dim=6,tolerance_weight=1.,action_weight=1.,
         attention='A reads A, T reads A and T',tolerance_lr=1e-4,
         ttc=dict(warmup=.2,ramp_end=.6,target=[.1,.05,.8,.05]), workers=1,
         source_counts=[304,76],windows=budget['valid_windows'])
c['monitor'].update(episodes=38,windows=114,per_source=19)
save('config',c)
print(len(rows),len(tasks),len(probes),max(r['lang'] for r in rows)[:20])
