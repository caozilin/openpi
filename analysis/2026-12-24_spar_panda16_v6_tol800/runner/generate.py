"""V6 replay selected 1221 layouts with label-derived predictions through the online EMA executor."""
from pathlib import Path
import base64,sys,json,hashlib,tempfile,os,io
from concurrent.futures import ProcessPoolExecutor,as_completed
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation as R
from PIL import Image
from tasktol.benchmark.environment import BenchmarkEnvironmentConfig,MuJoCoVLABenchmarkEnvironment
from tasktol.benchmark.runner import BenchmarkCase
from tasktol.data.task_sets import fixed_training_tasks
from tasktol.tolerance.oracle import TOLERANCE_MODE_POLICY_PREDICTED
from bounds import encode_bounds,values
from waypoint import VERSION,encode_arm,execute_waypoint
from episode_format import parse_tasktol_action_json
from panda_client import run_episode
from panda_state import observation_state
from spar.data_engine.conversation import build_kinematic_short_cot
root=Path(__file__).resolve().parent
items=json.loads((root/'targets.json').read_bytes())
tasks={t.task_id:(s.runtime_scene,t.runtime_task) for s,t in fixed_training_tasks()}
sha=lambda b:hashlib.sha256(b).hexdigest()
def clean(v):
    return int(v) if v==int(v) else v
def pack(g,event=None):
    arm=encode_arm(np.array(g['from_xyz']),R.from_rotvec(g['from_rv']).as_matrix(),
                   np.array(g['xyz']),R.from_rotvec(g['rv']).as_matrix())
    return dict(arm={k:clean(v) for k,v in arm.items()},gripper=dict(width={'close':-8,'open':8,None:0}[event]))
def assistant(act):
    thought=build_kinematic_short_cot(act)
    if thought.startswith('Hold pose') and any(act['arm'].values()):
        thought="Rotate the wrist." if any(act['arm'][k] for k in ('roll','pitch','yaw')) else "Make a small position adjustment."
    return {k:"<think>\n"+v+"\n</think>\n```json\n"+json.dumps(act)+"\n```" for k,v in [('fast',''),('think',thought)]}

def one(i,use,mode,base,scale=1.):
    e=items[i]
    assert e['episode']==i and use and scale==1. and e['source']==1
    raw=(root/'labels1221'/e['label_path']).read_bytes()
    assert sha(raw)==e['label_sha256']
    label=json.loads(raw)
    assert label['trajectory_sha256']==e['digest'] and all(e['bounds'][k]==label['subtasks'][0][k] for k in ('pregrasp','postgrasp'))
    name=e['task']
    scene,task=tasks[name]
    dest=base/f"{i:04d}_{int(use)}.json"
    if dest.exists():return json.loads(dest.read_bytes())['summary']
    render=mode=='record'
    if render:
        folder=base/f"{i:04d}_{int(use)}"
        folder.mkdir(exist_ok=True)
    calls=[]
    goals=e['goals']
    def action(j):
        if j<len(goals):
            g=goals[j]
            act=pack(g,g['event'])
            assert g['closed']==(act['gripper']['width']<0 if g['event'] else env.gripper_closed)
            phase=g['phase']
        else:
            act={'arm':dict.fromkeys(('x','y','z','roll','pitch','yaw'),0),'gripper':{'width':0}}
            phase='postgrasp' if env.gripper_closed else 'pregrasp'
        act['rotation_tolerance']=encode_bounds(e,j)
        return act,phase
    def post(endpoint,req):
        if endpoint=='/close':return
        j=len(calls)
        assert req['turn_index']==j and req['state']==observation_state(env)
        if j:assert req['prev_assistant_text']==calls[-1]['assistant']['think'] and env._frames[-1]['waypoint_end']['ready']
        act,phase=action(j)
        ans=assistant(act)
        assert parse_tasktol_action_json(ans['think'])==act
        digests=[]
        for v,st in enumerate(req['images']):
            raw=base64.b64decode(st,validate=True)
            digest=sha(raw)
            digests.append(digest)
            im=Image.frombytes('RGB',(512,384),raw)
            im.save(folder/f'{j:02d}_{v}.png',compress_level=1)
        if j==0:assert digests==e['reset'],(i,digests,e['reset'])
        calls.append(dict(frame=len(env._frames),state=req['state'],rgb=digests,assistant=ans,phase=phase,
             tail=j>=len(goals),gripper_event=goals[j]['event'] if j<len(goals) else None))
        return dict(prompt_schema=VERSION,text=ans["think"])
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        env=MuJoCoVLABenchmarkEnvironment(BenchmarkEnvironmentConfig(output_dir=Path(tmp)/'sim',robot_uid='panda',
            fixed_training=True,record_media=False,write_rollout=False,height=384,width=512,dataset_task_id=name,
            single_semantic_subtask=True,tolerance_mode=TOLERANCE_MODE_POLICY_PREDICTED,tolerance_prediction_ema_alpha=.25,predicted_tolerance_bounds_only=True))
        try:
            obs=env.reset(BenchmarkCase(scene=scene,task=task,seed=e['seed'],instruction=e['instruction'],maximum_steps=600))
            cnt=len(goals)+10
            if render:
                trace=run_episode(env,obs,post,episode_id=f'cubic_{i}',max_turns=cnt,max_ticks=600,use_tolerance=use)
                assert len(trace)==len(calls)
                for call,step in zip(calls,trace,strict=True):
                    assert call['frame']==step['start']
                    call.update(next_frame=step['end'],steps_10hz=step['end']-step['start'])
            else:
                for j in range(cnt):
                    if j:assert env._frames[-1]['waypoint_end']['ready']
                    act,phase=action(j)
                    start=len(env._frames)
                    _,done,n=execute_waypoint(env,act,budget=600-start,use_tolerance=use)
                    calls.append(dict(frame=start,next_frame=start+n,phase=phase))
                    if done:break
                else:env.mark_timeout()
            assert env.config.use_predicted_bounds_only
            for k,call in enumerate(calls):
                expected=values({'rotation_tolerance':encode_bounds(e,k)})
                for f in env._frames[call['frame']:call['next_frame']]:
                    pred=f['policy_task_tolerance_prediction']
                    assert np.allclose(expected,pred['rotation_tolerance_rad_raw'],rtol=0,atol=1e-12)
                    assert pred['descriptor_filter']['alpha']==.25 and f['tolerance']['mode']==TOLERANCE_MODE_POLICY_PREDICTED
                call['bounds']=expected
            res=env.result()
            gates=[env._frames[c['next_frame']-1]["waypoint_end"] for c in calls]
            summary=dict(index=i,task=name,seed=e['seed'],source=int(use),scale=scale,ok=bool(res.success),
                reason=str(res.termination_reason),n=len(calls),ticks=len(env._frames),
                last=gates[-1],phase=calls[-1]['phase'],extra=sum(z['extra'] for z in gates))
            record=dict(summary=summary,gates=gates,turns=calls)
            tmpfile=dest.with_suffix('.tmp')
            tmpfile.write_text(json.dumps(record,allow_nan=False))
            tmpfile.replace(dest)
            return summary
        finally:env.close()

if __name__=='__main__':
    mode,tag,scope,p=sys.argv[1:5]
    base=root/tag
    base.mkdir(exist_ok=True)
    jobs=[(i,bool(e['source']),1.) for i,e in enumerate(items) if e['source']]
    assert mode in ('record','audit')
    if scope.endswith('.json'):jobs=json.loads((root/scope).read_text())
    else:assert scope=='all' and len(jobs)==160
    counter=Counter()
    with ProcessPoolExecutor(int(p)) as pool:
        futures=[pool.submit(one,i,use,mode,base,scale) for i,use,scale in jobs]
        for k,f in enumerate(as_completed(futures),1):
            z=f.result()
            counter[z['reason']]+=1
            if not z['ok']:print('fail',z,flush=True)
            if k%40==0 or k==len(jobs):print(k,dict(counter),flush=True)
