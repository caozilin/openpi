"""Read-only summary in the model's rounded state representation. No new simulation."""
import json,hashlib,math,statistics,collections
from pathlib import Path
base=Path(__file__).resolve().parent/'runner'
path=base/'state_view/all_turns.jsonl'
digest=hashlib.sha256(path.read_bytes()).hexdigest()
assert digest==json.loads((base/'training_request.json').read_text())['labels_sha256']
rows=[json.loads(s) for s in path.read_text().splitlines()]
def stats(x):
    return dict(n=len(x),mean=statistics.mean(x),median=statistics.median(x),p95=sorted(x)[math.ceil(len(x)*.95)-1],maximum=max(x))
report=dict(labels=digest,frames=sum(r['original_frames'] for r in rows),rounds=stats([len(r['turns']) for r in rows]))
for typ,name in [(0,'nominal'),(1,'tolerance')]:
    subset=[r for r in rows if r['observation_source']==typ]
    tasks=collections.Counter(r['task_id'] for r in subset)
    assert len(tasks)==19 and set(tasks.values())=={4 if typ else 16}
    turns=[t for r in subset for t in r['turns']]
    def gap(q):return stats([10*math.dist(t['state']['ee_cm'],t['state']['nominal_cm']) for t in q])
    report[name]=dict(episodes=len(subset),translation_gap_mm=gap(turns),close_gap_mm=gap([t for t in turns if t['gripper_event']=='close']))
turns=[t for r in rows for t in r['turns']]
actions=[json.loads(t['assistant']['think'].split('```json\n')[1].split('```')[0])['arm'] for t in turns]
dist=[10*math.hypot(a['x'],a['y'],a['z']) for a in actions]
report.update(translation_step_mm=stats(dist),le5mm=sum(d<=5 for d in dist),original_frames_per_step=stats([t['next_frame']-t['frame'] for t in turns]))
r=next(r for r in rows if r['task_id']=='cylinder_target' and r['seed']==12)
t=r['turns'][6]
assert r['observation_source']==1 and (t['frame'],t['next_frame'])==(48,49)
report['example']=dict(episode=r['episode'],task=r['task_id'],seed=r['seed'],turn=7,record=t,
    next_nominal_cm=r['turns'][7]['state']['nominal_cm'],rotation_gap_deg=math.degrees(math.hypot(*t['state']['ee_minus_nominal_rotvec_rad'])))
print(json.dumps(report,indent=2))
