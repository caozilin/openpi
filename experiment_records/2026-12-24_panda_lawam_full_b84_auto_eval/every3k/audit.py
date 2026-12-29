"""Require complete primary outcomes and physical pairing before promoting a checkpoint."""
from collections import Counter
import hashlib,json,math,subprocess,sys
from common import R,BASE,commit,read,digest,root,tasks,winner

FIELDS=('object_layout','active_scene_bodies','table_offset_m','front_camera_local_translation_m',
        'front_camera_local_angles_deg','lighting_brightness')

def audit_job(j,step,sha):
    group=j['group']
    path=root(group,step)/j['name']/str(j['seed'])
    rec=read(path/'result.json')
    assert rec['job']==j['job_id'] and rec['sha']==sha and rec['step']==step
    assert rec['sampling_seed']==j['sampling_seed'] and rec['gpu']==j['gpu']
    r=rec['result']
    assert type(r['success']) is bool and len(rec['initial'])==64
    ep=path/rec['attempt']/'episode'
    doc=read(ep/'rollout.json')
    m=doc['episode']
    trace=doc['rollout']
    mode=j['config']['tolerance_mode']
    assert m['seed']==j['seed']==r['seed'] and m['task']==j['task']['task_id'] and m['scene']==j['task']['scene']
    assert m['instruction']==j['instruction'] and m['frequency_hz']==10 and m['tolerance_mode']==mode
    assert m['action_damping_mode']=='leaky-envelope'
    assert m['result']['success']==r['success'] and m['result']['termination_reason']==r['termination_reason']
    assert len(trace)==r['frames']>0 and r['policy_calls']==(len(trace)+4)//5
    dr=m['domain_randomization']
    assert dr['fixed_training'] and dr['seed_routing']['object_layout_seed']==j['seed']
    if group in ('dataset','preset'):
        ex=read(BASE/j['training_path']/'trajectory.json')['episode']
        assert ex['seed']==j['seed'] and ex['instruction']==j['instruction']
        assert all(dr[k]==ex['domain_randomization'][k] for k in FIELDS),j['job_id']
    start=trace[0]
    layout=dict(scene=m['scene'],params=dr,seed=m['seed'],task=m['task'],joint=start['joint_state'],
                ee=start['ee_state'],gripper=start['gripper_state'])
    physics=hashlib.sha256(json.dumps(layout,sort_keys=True).encode()).hexdigest()
    active=0
    for row in trace:
        for values in [row['action'],row['optimizer']['joint_target_rad']]:
            assert len(values)==7 and all(map(math.isfinite,values))
        a=row['tolerance']
        assert row['policy_task_tolerance_prediction'] is None and a['mode']==mode
        if group=='preset':
            assert a['frame_mode']==j['frame_mode']=='realtime_nominal'
        if group=='preset' and row['phase'] in ('pregrasp','postgrasp'):
            bounds=j['bounds'][int(row['phase']=='postgrasp')]
            assert len(a['rotation_tolerance_rad'])==6 and all(abs(x-y)<=1e-8 for x,y in zip(a['rotation_tolerance_rad'],bounds))
            assert a['ranged_axes']==[max(bounds[i:i+2])>0 for i in (0,2,4)]
        else:
            assert a['ranged_axes']==[False]*3
        active+=int(any(a['ranged_axes']))
    files={'receipt':digest(path/'result.json'),'rollout':digest(ep/'rollout.json')}
    for cam in ['main','wrist']:
        video=ep/(cam+'_rgb.mp4')
        n=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=nb_frames',
                                   '-of','default=nw=1:nk=1',str(video)])
        assert int(n)==len(trace)
        files[cam]=digest(video)
    return dict(step=step,model_sha=sha,group=group,task=j['name'],seed=j['seed'],sampling_seed=j['sampling_seed'],
                success=r['success'],reason=r['termination_reason'],frames=len(trace),calls=r['policy_calls'],
                active=active,physics=physics,initial=rec['initial'],episode=str(ep),hashes=files,
                attempts=len(list(path.glob('attempt_*'))))

def run(phase):
    plan=read(R/'plan.json')
    final=phase=='final'
    step=read(R/'selection.json')['winner'] if final else int(phase)
    sha=read(R/f'weights_{step}.json')['sha']
    groups={}
    records={}
    for s,g in tasks(phase,plan,step):
        jobs=plan['groups'][g]
        if g!='mini_dataset':
            assert len(list(root(g,s).glob('*/*/result.json')))==len(jobs)
        rows=[audit_job(j,s,sha) for j in jobs]
        assert len({(x['task'],x['seed']) for x in rows})==len(jobs)==(800 if final else 40)
        good=sum(x['success'] for x in rows)
        by_task={}
        for k in sorted({x['task'] for x in rows}):
            sub=[x for x in rows if x['task']==k]
            by_task[k]=[sum(x['success'] for x in sub),len(sub)]
        groups[g]=dict(success=good,n=len(rows),rate=good/len(rows),by_task=by_task,
                       reasons=Counter(x['reason'] for x in rows),extra_attempts=sum(x['attempts']-1 for x in rows))
        records[g]=rows
        print(g,step,good,len(rows),flush=True)
    report=dict(plan_sha=digest(R/'plan.json'),step=step,model_sha=sha,groups=groups)
    if final:
        old=read(R/f'episodes_{step}.json')['mini_dataset']
        index={(x['task'],x['seed']):x for x in records['dataset']}
        assert len(old)==40 and all(index[row['task'],row['seed']]==row for row in old)
        pairs=list(zip(records['dataset'],records['preset']))
        assert len(pairs)==800 and all(all(x[k]==y[k] for k in ('task','seed','physics','sampling_seed')) for x,y in pairs)
        report.update(reused_dataset=40,exact_input_pairs=sum(x['initial']==y['initial'] for x,y in pairs),
                      paired_off_on=Counter(str(int(x['success']))+str(int(y['success'])) for x,y in pairs))
    commit(R/f'episodes_{phase}.json',records)
    report['episodes_sha']=digest(R/f'episodes_{phase}.json')
    commit(R/f'summary_{phase}.json',report)

def select():
    plan=read(R/'plan.json')
    scores={}
    pairs={}
    for step in plan['steps']:
        summary=read(R/f'summary_{step}.json')
        assert summary['plan_sha']==digest(R/'plan.json') and summary['model_sha']==read(R/f'weights_{step}.json')['sha']
        path=R/f'episodes_{step}.json'
        assert digest(path)==summary['episodes_sha']
        records=read(path)
        if step in plan['candidates']:
            scores[step]=[x['success'] for x in records['mini_random']]
        for group,rows in records.items():
            for row in rows:
                pairs.setdefault((group,row['task'],row['seed']),[]).append(row)
    assert len(pairs)==80 and all(len(a)==9 and len({(x['physics'],x['sampling_seed']) for x in a})==1 for a in pairs.values())
    commit(R/'selection.json',dict(winner=winner(scores),random_success={str(k):sum(v) for k,v in scores.items()},
            per_candidate=40,metric='mini_random only, ties favor later step',exact_input_groups=sum(len(set(x['initial'] for x in a))==1 for a in pairs.values())))

if __name__=='__main__':
    if sys.argv[1]=='select':
        select()
    else:
        run(sys.argv[1])
