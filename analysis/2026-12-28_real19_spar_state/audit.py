"""Independently compare every sparse action against the raw OFF sample and every label against v2."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
from build import VIEW,off,paired,read,save,HERE,sha,ROOT
sys.path.insert(0,str(ROOT.parent/'spar'))
from spar.data_engine.robodesk import matrix_to_rpy,compact_rpy_delta
from examples.spar_tasktol.serve_real import decode,state_for_model
from episode_format import parse_tasktol_action_json
records=list(map(json.loads,(VIEW/'all_turns.jsonl').read_bytes().splitlines()))
assert len(records)==380
summary=[];changes=0;maxdiff=0;ev=0
for i,record in enumerate(records):
    row=off[i]
    ref=read(row['source'])['frames']
    obs=read(paired[i]['source'])['frames'] if i in paired else ref
    assert len(ref)==len(obs)==record['original_frames']
    spec=read(row['labels'])
    assert spec['rotation_tolerance_order']==[a+'_'+d for a in ['rx','ry','rz'] for d in ['negative','positive']]
    stages=[s for s in spec['segments'] for f in range(s['start'],s['end'])]
    nxt=0;closed=0;diffs=[];grips=[]
    poses=np.asarray([x['state'][:6] for x in ref],dtype='f').astype(float)
    p=poses[0,:3];r=R.from_rotvec(poses[0,3:]).as_matrix()
    for t in record['turns']:
        a,b=t['frame'],t['next_frame']
        assert a==nxt and 0<b-a<=30
        nxt=b
        seg=stages[a];s=seg['effective_phase'];sub=seg['semantic_subtask_index']
        assert t['phase']==s and t['subtask']==sub
        v=seg['rotation_tolerance_rad']
        if s in ['grasp','release']:
            name='postgrasp' if s=='grasp' else 'pregrasp'
            v=next((g['rotation_tolerance_rad'] for g in spec['segments'] if g['start']>a and g['effective_phase']==name),[0]*6)
        assert np.allclose(np.floor(np.asarray(v)*100+1e-9)/100,t['bounds'],rtol=0,atol=1e-12)
        action=parse_tasktol_action_json(t['assistant']['think'])
        xyz=[round(float(u),2) for u in 100*(poses[b,:3]-poses[a,:3])]
        rot=compact_rpy_delta(*(matrix_to_rpy(R.from_rotvec(poses[k,3:]).as_matrix()) for k in (a,b)))
        expected=xyz+[round(float(u),3) for u in rot]
        assert [action['arm'][k] for k in ['x','y','z','roll','pitch','yaw']]==expected
        sample=obs[a]
        measured=np.asarray(sample['state'][:6],dtype='f').astype(float)
        snap=dict(nominal_m=p,nominal_R=r,measured_m=measured[:3],measured_R=R.from_rotvec(measured[3:]).as_matrix(),width_m=float(np.float32(sample['gripper']['width_m'])),closed_cmd=closed)
        assert state_for_model(snap)==t['state']
        current=int(ref[a]['action'][6]>0)
        assert action['gripper']['width']==(closed-current)*8
        if closed!=current:grips.append(a)
        closed=current
        y=decode(t['assistant']['think'],snap)
        assert list(y['rotation_tolerance_rad'])==t['bounds']
        p,r=y['position_m'],y['rotation_matrix']
        diffs.append([np.linalg.norm(p-poses[b,:3])*1000,R.from_matrix(r@R.from_rotvec(poses[b,3:]).as_matrix().T).magnitude()])
        if i in paired and np.linalg.norm(measured-poses[a])>1e-7:changes+=1
    assert nxt==len(ref)-1
    assert grips==[j for j,x in enumerate(ref) if (x['action'][6]>0)!=(j>0 and ref[j-1]['action'][6]>0)]
    ev+=len(grips);summary.append({'id':row['id'],'events':grips,'max':np.max(diffs,axis=0).tolist(),'n':len(diffs)})
print('verified',len(summary),sum(x['n'] for x in summary),ev,changes,flush=True)
save(HERE/'audit.json',dict(labels=sha(VIEW/'all_turns.jsonl'),changed_tol_poses=changes,episodes=summary))
