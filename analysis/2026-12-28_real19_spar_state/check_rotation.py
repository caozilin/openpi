import numpy as np, json,sys
from pathlib import Path
from build import VIEW,HERE,ROOT,nom,save
import check_context as c
from scipy.spatial.transform import Rotation
from spar.data_engine.robodesk import matrix_to_rpy
from episode_format import parse_tasktol_action_json
audit=json.load(open(HERE/'audit.json'))['episodes']
idx=max(range(len(audit)),key=lambda j:audit[j]['max'][1])
record=json.loads((VIEW/'all_turns.jsonl').read_bytes().splitlines()[idx])
d=c.read_data(nom,idx)['state']
rot=Rotation.from_rotvec(d[:,3:6]).as_matrix()
p=d[0,:3];r=rot[0];rows=[]
for u,t in enumerate(record['turns']):
    a,b=t['frame'],t['next_frame']
    arm=parse_tasktol_action_json(t['assistant']['think'])['arm']
    rpy=list(map(float,matrix_to_rpy(r)));raw=list(map(float,matrix_to_rpy(rot[a])))
    p,r=c.decode_arm(p,r,arm)
    _,r0=c.decode_arm(p,rot[a],arm)
    err=float(Rotation.from_matrix(r@rot[b].T).magnitude())
    direct=float(Rotation.from_matrix(r0@rot[b].T).magnitude())
    rows.append(dict(turn=u+1,frame=a,next_frame=b,raw_rpy=raw,previous_nominal_rpy=rpy,arm=arm,direct_rad=direct,accumulated_rad=err))
save(HERE/'rotation_peak.json',dict(id=audit[idx]['id'],turns=rows))
print(audit[idx]['id'],max(r['direct_rad'] for r in rows))
for u in rows:
    if u['accumulated_rad']>.01:print(u['turn'],round(u['accumulated_rad'],5),[round(x,4) for x in u['raw_rpy']],[round(x,4) for x in u['previous_nominal_rpy']])
