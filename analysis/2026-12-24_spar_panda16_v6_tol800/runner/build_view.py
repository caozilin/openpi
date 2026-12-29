"""Bundle exact V6 decision inputs with the same next command that the online client executed."""
from typing import Any
from bounds import encode_bounds, values
import ast,json,io,time,hashlib,random
from collections import Counter
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
from episode_format import parse_tasktol_action_json,PROMPT_SCHEMA_VERSION
root=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):
    t=p.with_suffix('.pending')
    t.write_text(json.dumps(x,indent=2,allow_nan=False))
    t.replace(p)
view=root/'state_view'
targets=read(root/'targets.json')
assert len(targets)==800 and Counter(e['source'] for e in targets)=={0:640,1:160}
old=root.parent/'spar_panda16_cubic_1000_20261224'
assert sha(old/'state_view/final_audit.json')=='a9976c676fad896bb8888b67054a9efc07cc46cab689d0165d3a319e79f8d509'
prior=read(old/'state_view/final_audit.json')
assert sha(old/'state_view/all_turns.jsonl')==prior['labels_sha256']
raw_old=list(map(json.loads,(old/'state_view/all_turns.jsonl').read_bytes().splitlines()))
def captured(i):
    return (root/'recorded_ema'/f'{i:04}_1.json') if targets[i]['source'] else (old/'recorded'/f'{i:04}_0.json')
def origact(txt):
    return json.loads(txt.split('```json\n')[-1].split('\n```')[0])
def add_bounds(turn,e,j):
    for k in ('think','fast'):
        prefix,js=turn['assistant'][k].split('```json\n')
        a=origact(turn['assistant'][k])
        assert set(a)=={'arm','gripper'}
        a['rotation_tolerance']=encode_bounds(e,j)
        turn['assistant'][k]=prefix+'```json\n'+json.dumps(a)+'\n```'
    turn['bounds']=values(a)

view.mkdir(exist_ok=True)
(view/'data/chunk-000').mkdir(parents=True,exist_ok=True)
def pack(i):
    import numpy as np
    e=targets[i]
    assert i==e['episode']
    key=f"{i:04}_{int(e['source'])}"
    folder=captured(i).with_suffix('')
    record=read(folder.with_suffix('.json'))
    proof=read(root/'audit_ema'/(key+'.json')) if e['source'] else record
    z=record['summary']
    assert z['task']==e['task'] and z['seed']==e['seed']
    assert sha(root/'labels1221'/e['label_path'])==e['label_sha256']
    ref=prior['receipts'][i]
    assert ref['episode']==i and raw_old[i]['trajectory_sha256']==e['digest']
    assert raw_old[i]['task_id']==e['task'] and raw_old[i]['seed']==e['seed']
    if not e['source']:
        assert ref['capture_sha256']==sha(captured(i))
        for j,t in enumerate(record['turns']):add_bounds(t,e,j)
    else:
        assert all(t['bounds']==u['bounds'] for t,u in zip(record['turns'],proof['turns'],strict=True))
    assert z['ok'] and z['reason']=='success' and z['index']==i and z['source']==e['source']
    assert z['scale']==1.
    # Keep the original render as the only training timeline. Independently
    # executed controllers can settle on different ticks under contact.
    for field in ('index','task','seed','source','scale','ok','reason','n','phase'):
        assert z[field]==proof['summary'][field],(key,field)
    for t,x,y in zip(record['turns'],record['gates'],proof['gates'],strict=True):
        assert x['move']==y['move'] and x['terminal']==y['terminal']
        if x['tick']!=y['tick']:
            print('independent timing',key,t['frame'],x,y,flush=True)
        if not y['terminal']:
            assert y['ready'] and y['grip'] and y['tick']==y['move']+y['extra'] and 0<=y['extra']<=10
            assert y['dp_mm']<3 and y['dr_rad']<.02 and y['v_mm_s']<30 and y['omega']<.15
    path='data/chunk-000/episode_%06d.parquet'%i
    cols=['image','wrist_image']
    turns=record['turns']
    assert turns[0]['rgb']==e['reset'] and z['n']==len(turns)==len(record['gates'])
    frames=[None]*z['ticks']
    rows=[[] for _ in cols]
    for j,turn in enumerate(turns):
        gate=record['gates'][j]
        assert turn['frame']==(0 if j==0 else turns[j-1]['next_frame'])
        assert turn['next_frame']-turn['frame']==turn['steps_10hz']==gate['tick']
        assert gate['extra']==max(0,gate['tick']-gate['move'])<=10
        if j<len(turns)-1:
            assert gate['ready'] and not gate['terminal'] and gate['grip']
            assert gate['dp_mm']<3 and gate['dr_rad']<.02 and gate['v_mm_s']<30 and gate['omega']<.15
        else:assert gate['terminal']
        a=parse_tasktol_action_json(turn['assistant']['think'])
        assert a==parse_tasktol_action_json(turn['assistant']['fast'])
        assert a['rotation_tolerance']==encode_bounds(e,j) and values(a)==turn['bounds']
        if j<len(raw_old[i]['turns']):
            orig=raw_old[i]['turns'][j]
            assert dict(arm=a['arm'],gripper=a['gripper'])==origact(orig['assistant']['think'])
            assert turn['state']['nominal_cm']==orig['state']['nominal_cm'] and turn['state']['nominal_R6']==orig['state']['nominal_R6']
        if j<len(e['goals']):
            g=e['goals'][j]
            assert [a['arm'][k] for k in ('x','y','z')]==[round(float(x),2) for x in np.subtract(g['xyz'],g['from_xyz'])*100]
            assert turn['gripper_event']==g['event']
            assert a["gripper"]["width"]=={'open':8,'close':-8,None:0}[g['event']]
            assert turn['state']['closed_cmd']==int(not g['closed'] if g['event'] else g['closed'])
        else:assert turn['tail'] and not any(a['arm'].values()) and a['gripper']['width']==0
        frames[turn['frame']]=j
    assert turns[-1]['next_frame']==len(frames)
    dst=view/path
    if not e['source']:
        assert path==ref['path'] and sha(old/'state_view'/path)==ref['sha256']
        if not dst.exists():dst.symlink_to(old/'state_view'/path)
        assert dst.resolve()==(old/'state_view'/path).resolve()
    for k in range(2):
        rows[k]=[None if j is None else dict(bytes=(folder/f'{j:02}_{k}.png').read_bytes()) for j in frames]
    typ=pa.struct([('bytes',pa.binary())])
    table=pa.Table.from_arrays([pa.array(c,type=typ) for c in rows],names=cols)
    dst=view/path
    tmp=dst.with_suffix('.tmp')
    exists=dst.exists()
    if not exists:
        assert not tmp.exists()
        pq.write_table(table,tmp,compression='NONE',use_dictionary=False)
    with pq.ParquetFile(dst if exists else tmp) as f:
        stored=f.read()
        assert stored.equals(table),key
        decoded=stored.to_pylist()
    for t in turns:
        for k,name in enumerate(cols):
            im=Image.open(io.BytesIO(decoded[t['frame']][name]['bytes']))
            assert im.size==(512,384) and im.mode=='RGB'
            assert hashlib.sha256(im.tobytes()).hexdigest()==t['rgb'][k]
        del t['rgb']
    if not exists:tmp.replace(dst)
    entry=dict(episode=i,suite='panda16',task_id=e['task'],seed=e['seed'],observation_source=int(e['source']),
              task=e['instruction'],original_frames=len(frames),parquet=path,camera_columns=cols,camera_resolution=[512,384],
              trajectory_sha256=e['digest'],rule_version=PROMPT_SCHEMA_VERSION,turns=turns)
    return entry,dict(episode=i,path=path,sha256=sha(dst),capture_sha256=sha(folder.with_suffix('.json')))
if __name__=='__main__':
    assert not (root/'training_request.json').exists()
    assert all((root/(d+'.exit')).read_text().strip()=='0' for d in ('audit_ema','recorded_ema'))
    with ProcessPoolExecutor(12) as pool:
        records,receipts=zip(*pool.map(pack,range(800)))
    cases=[]; images=[]; counts=Counter()
    reset=records[0]['turns'][0]['state']
    assert len({(t["task"],t["seed"]) for t in targets})==800
    for i,e in enumerate(targets):
        r=records[i]
        calls=read(captured(i))['turns']
        images.append(dict(episode=i,rgb=[z['rgb'] for z in calls]))
        assert calls[0]['state']==reset
        cases.append(dict(task=e['task'],seed=e['seed'],episode=i,instruction=e['instruction'],trajectory_sha256=e['digest'],reset_rgb_sha256=e['reset'],reset_state=reset))
        counts[e['source']]+=len(calls)
    assert Counter(t['source'] for t in targets)=={0:640,1:160}
    file=view/'all_turns.jsonl'
    file.write_text(''.join(json.dumps(r,allow_nan=False,ensure_ascii=False)+'\n' for r in records))
    assert cases==read(old/'all_cases.json')
    save(root/'all_cases.json',cases)
    save(root/'images.json',images)
    save(view/'view_audit.json',dict(episodes=800,schema=PROMPT_SCHEMA_VERSION,turns=counts,reset_state=reset,
            labels_sha256=sha(file),source_sha256=sha(root/'targets.json'),verified_rgb=sum(counts.values())*2,
            images_sha256=sha(root/'images.json')))
    save(view/'final_audit.json',dict(labels_sha256=sha(file),receipts=receipts))
    # Invoke the frozen sampler's exact implementation with refreshed turn counts.
    fn=next(x for x in ast.parse((root/'code/sampler.py').read_bytes()).body if getattr(x,'name','')=='build_step_plan')
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'build_step_plan','exec'))
    plan=build_step_plan(dict(enumerate(records)),800,8,2,42)
    (root/'plan.json').write_text(json.dumps(plan,separators=(',',':')))
    print('verified',counts,sha(file),sha(root/'plan.json'),flush=True)

    draws=Counter(targets[i]['source'] for b in plan for rank in b for i in rank)
    assert draws=={0:8576,1:4224}
    assert all(len(set(sum(b,[])))==16 for b in plan)
    print('draws',draws,flush=True)
    (root/'data.sha256').write_text(''.join(z['sha256']+'  state_view/'+z['path']+'\n' for z in receipts)+sha(file)+'  state_view/all_turns.jsonl\n')
