"""Build a measured-waypoint SPAR view. Run from the project via build.sh."""
from pathlib import Path
import json, hashlib,sys,io
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.spatial.transform import Rotation as R
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DST=HERE/'runner'
VIEW=DST/'state_view'
sys.path.insert(0,str(HERE.parent/'2026-12-28_real19_spar_context'))
sys.path.insert(0,str(DST/'code'))
from sampler import build_step_plan
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def save(p,x):
    tmp=p.with_suffix('.writing')
    tmp.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=1)+'\n')
    tmp.replace(p)
def meta(p):return read(p/'meta/tasktol_conversion.json')['episodes']
base=ROOT/'data/lerobot/caozilin'
nom=base/'tasktol_real_1228_19x20_nom'
tol=base/'tasktol_real_1228_19x4_tol'
off=meta(nom)
paired={e['nominal_episode_index']:e for e in meta(tol)}
assert len(paired)==76 and len(off)==380
stages=['pregrasp','grasp','postgrasp','release']
def data(i):
    import check_context as c
    from examples.spar_tasktol.serve_real import decode,state_for_model
    c.cfg=c.TokenizerConfig(pos_chord_tol_cm=.5,rot_geodesic_tol_rad=.1,max_step_pos_cm=7.99,max_step_rot_rad=1.598,max_frames_per_step=30)
    src=off[i]
    obs=paired.get(i,src)
    assert src['episode_index']==i==obs['nominal_episode_index']
    assert obs['nominal_sha256']==sha(src['source'])==src['source_sha256']
    assert obs['id']==src['id'] and obs['frames']==src['frames'] and obs['prompt']==src['prompt']
    assert obs['label_sha256']==src['label_sha256']==sha(src['labels'])
    d=c.read_data(nom,i)
    o=c.read_data(tol,obs['episode_index']) if i in paired else d
    for key in ['actions','nominal_episode_index','effective_phase','semantic_subtask_index','rotation_tolerance']:
        assert np.array_equal(o[key],d[key]),(i,key)
    assert np.all(o['trajectory_is_tolerance']==int(i in paired))
    poses=d['state'];n=len(poses)
    assert n==src['frames'] and np.all(o['nominal_episode_index']==i)
    spec=read(src['labels'])
    assert spec['schema']=='tasktol_real_rotation_tolerance/2.0' and spec['frame_count']==n
    phase=d['effective_phase'].reshape(n).astype(int)
    sid=d['semantic_subtask_index'].reshape(n).astype(int)
    grip=d['actions'][:,6]>0
    assert np.array_equal(grip,np.isin(phase,[1,2]))
    labels={}; pos=0
    for s in spec['segments']:
        a,b=s['start'],s['end']
        assert pos==a<b<=n
        key=(int(s['semantic_subtask_index']),s['effective_phase'])
        assert np.all(phase[a:b]==stages.index(key[1])) and np.all(sid[a:b]==key[0])
        v=s['rotation_tolerance_rad']
        assert np.all(d['rotation_tolerance'][a:b]==np.asarray(v,dtype='f'))
        if key[1] in ('pregrasp','postgrasp'):
            assert labels.setdefault(key,v)==v
        else:assert not any(v)
        pos=b
    assert pos==n
    anchors={0,n-1}
    for x in [sid,phase,grip,*d['rotation_tolerance'].T]:
        anchors.update((np.flatnonzero(np.diff(x))+1).tolist())
    wp=c.points(poses,anchors)
    assert anchors<=set(wp)
    if grip[-1]!=grip[-2]:wp.append(n-1)
    rots=R.from_rotvec(poses[:,3:6]).as_matrix()
    p=poses[0,:3].copy(); r=rots[0].copy(); closed=False
    turns=[]; err=[]; events=[]
    for a,b in zip(wp[:-1],wp[1:],strict=True):
        x=o['state'][a];w=float(2*x[6])
        snap=dict(nominal_m=p,nominal_R=r,measured_m=x[:3],measured_R=R.from_rotvec(x[3:6]).as_matrix(),width_m=w,closed_cmd=int(closed))
        state=state_for_model(snap)
        # Both operands are the paired OFF demonstration's measured TCP poses.
        arm=c.encode_arm(poses[a,:3],rots[a],poses[b,:3],rots[b])
        arm={k:int(v) if int(v)==v else v for k,v in arm.items()}
        event=('close' if grip[a] else 'open') if closed!=grip[a] else None
        if event:events.append(a)
        closed=bool(grip[a])
        st=stages[phase[a]]; j=int(sid[a])
        key=(j,'postgrasp') if st=='grasp' else (j+1,'pregrasp') if st=='release' else (j,st)
        assert key in labels or (st=='release' and j==max(sid)),(src['id'],key)
        v=labels.get(key,[0]*6)
        act=dict(arm=arm,gripper=dict(width={'close':-8,'open':8,None:0}[event]))
        prefix=c.assistant(act).split('```json\n')[0]
        act['rotation_tolerance']=c.encode_bounds({'goals':[{'label_phase':'v'}],'bounds':{'v':v}},0)
        text=prefix+'```json\n'+json.dumps(act)+'\n```'
        decoded=decode(text,snap)
        assert decoded['gripper_event']==(event or 'hold')
        p1,r1=c.decode_arm(p,r,arm)
        assert np.array_equal(p1,decoded['position_m']) and np.allclose(r1,decoded['rotation_matrix'],atol=1e-12)
        bounds=decoded['rotation_tolerance_rad']
        assert np.all(bounds<=np.asarray(v)+1e-10) and np.max(v-bounds)<.01000001
        dist=float(np.linalg.norm(p1-p)); ang=float(R.from_matrix(r1@r.T).magnitude())
        assert dist<=.08000001 and ang<=1.6000001
        p,r=p1,r1
        err.append([1000*np.linalg.norm(p-poses[b,:3]),R.from_matrix(r@rots[b].T).magnitude(),dist*100,ang])
        turns.append(dict(frame=a,next_frame=b,phase=st,subtask=j,label_phase=list(key) if key in labels else 'strict',
                          state=state,assistant=dict(think=text),gripper_event=event,bounds=bounds.tolist()))
    assert events==np.flatnonzero(np.diff(np.r_[False,grip])).tolist()
    task,seed=src['id'].split('/')
    rec=dict(episode=i,suite='real19',task_id=task,seed=int(seed.split('_')[-1]),observation_source=int(i in paired),task=src['prompt'],
             original_frames=n,parquet='data/chunk-000/episode_%06d.parquet'%i,camera_columns=['image','wrist_image'],
             camera_resolution=[512,384],trajectory_sha256=src['source_sha256'],label_sha256=src['label_sha256'],
             observation_sha256=obs['source_sha256'],rule_version=c.PROMPT_SCHEMA_VERSION,turns=turns)
    counts=c.lengths(rec)
    prompt=''.join(c.build_episode_segments(c.proc,rec)[0][:-1])
    last=len(c.tokenizer.encode(prompt,add_special_tokens=False).ids)
    stats=dict(episode=i,id=src['id'],turns=len(turns),images=len(turns)*2,assistant_tokens=sum(counts[1::2]),total_tokens=sum(counts),
               max_answer=max(counts[1::2]),last_with_512=last+512,all_answers_512=sum(counts[::2])+len(turns)*512,events=events,
               peaks=np.max(err,axis=0).tolist())
    return rec,stats
def pack(i):
    import pyarrow as pa,pyarrow.parquet as pq,cv2
    from PIL import Image
    cv2.setNumThreads(1)
    rec=records[i];obs=paired.get(i,off[i]); n=rec['original_frames']
    assert sha(obs['source'])==obs['source_sha256']
    use={t['frame'] for t in rec['turns']}
    assert len(use)==len(rec['turns'])
    cols=[];rgb=[]
    for camera in ['cam1.mp4','cam2.mp4']:
        file=Path(obs['source']).parent/camera
        assert sha(file)==obs[camera+'_sha256']
        cap=cv2.VideoCapture(str(file),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
        assert cap.isOpened()
        cells=[None]*n; hashes=[]
        try:
            for j in range(n):
                assert cap.grab(),(file,j)
                if j not in use:continue
                ok,im=cap.retrieve()
                assert ok and im.shape==(480,640,3)
                im=cv2.resize(im,(512,384),interpolation=cv2.INTER_LINEAR)
                ok,encoded=cv2.imencode('.webp',im,[cv2.IMWRITE_WEBP_QUALITY,101])
                assert ok
                payload=encoded.tobytes(); rgbim=Image.open(io.BytesIO(payload))
                pixels=rgbim.tobytes()
                assert rgbim.mode=='RGB' and rgbim.size==(512,384) and pixels==cv2.cvtColor(im,cv2.COLOR_BGR2RGB).tobytes()
                hashes.append(hashlib.sha256(pixels).hexdigest())
                cells[j]={'bytes':payload}
            assert not cap.grab()
        finally:cap.release()
        cols.append(pa.array(cells,type=pa.struct([('bytes',pa.binary())])))
        rgb.append(hashes)
    table=pa.Table.from_arrays(cols,names=rec['camera_columns'])
    dest=VIEW/rec['parquet'];tmp=dest.with_suffix('.writing')
    if not dest.exists():pq.write_table(table,tmp,compression='NONE',use_dictionary=False)
    assert pq.ParquetFile(dest if dest.exists() else tmp).read(use_threads=False).equals(table)
    if not dest.exists():tmp.replace(dest)
    return dict(episode=i,path=rec['parquet'],bytes=dest.stat().st_size,sha256=sha(dest),rgb=rgb)
if __name__=='__main__':
    if sys.argv[1]=='labels':
        import check_context as c
        c.reference_parity()
        with ProcessPoolExecutor(3) as pool:
            records,stats=zip(*pool.map(data,range(380)))
        assert len(set((r['task_id'],r['seed']) for r in records))==380
        assert all(v==16 if k[1]==0 else v==4 for k,v in Counter((r['task_id'],r['observation_source']) for r in records).items())
        plan=build_step_plan(dict(enumerate(records)),800,8,2,42)
        assert all(len(set(sum(b,[])))==16 for b in plan)
        draws=Counter(records[i]['observation_source'] for b in plan for rank in b for i in rank)
        assert draws=={0:8576,1:4224}
        (VIEW/'all_turns.jsonl').write_text(''.join(json.dumps(x,allow_nan=False,ensure_ascii=False)+'\n' for x in records))
        save(DST/'lengths.json',{'episodes':stats});save(DST/'plan.json',plan)
        summary=dict(episodes=len(stats),turns=sum(r['turns'] for r in stats),events=sum(len(r['events']) for r in stats),draws=draws,
                     max_values={k:max(r[k] for r in stats) for k in ['turns','images','assistant_tokens','total_tokens','last_with_512','max_answer','all_answers_512']},
                     over70=sum(r['turns']>70 for r in stats),stress_over=sum(r['all_answers_512']>65536 for r in stats),
                     peaks=np.max([r['peaks'] for r in stats],axis=0).tolist(),longest=max(stats,key=lambda r:r['total_tokens']))
        save(HERE/'labels.json',summary);print(summary)
        assert not summary['over70'] and summary['max_values']['last_with_512']<=65536 and summary['max_values']['max_answer']<512
    elif sys.argv[1]=='images':
        records=list(map(json.loads,(VIEW/'all_turns.jsonl').read_bytes().splitlines()))
        with ProcessPoolExecutor(4) as pool:
            receipts=[]
            for row in pool.map(pack,range(380)):
                receipts.append(row)
                print(row['episode'],row['bytes'],flush=True)
        save(HERE/'pixels.json',receipts)
        for row in receipts:del row['rgb']
        save(VIEW/'final_audit.json',dict(labels_sha256=sha(VIEW/'all_turns.jsonl'),receipts=receipts))
        print('bytes',sum(r['bytes'] for r in receipts))
