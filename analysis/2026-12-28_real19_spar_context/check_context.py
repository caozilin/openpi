"""Read-only SPAR V6 context planning. The real waypoint training view is not frozen."""
from pathlib import Path
import csv
import json
import hashlib
import sys
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
from jinja2 import Environment
from scipy.spatial.transform import Rotation
from tokenizers import Tokenizer

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
V6 = ROOT / 'analysis/2026-12-24_spar_panda16_v6_tol800'
CODE = V6/'runner/code'
sys.path[:0] = [str(CODE), str(ROOT.parent/'spar')]
from spar.data_engine.conversation import build_kinematic_short_cot
from spar.data_engine.tokenization import TokenizerConfig, _segment_within_bounds
from episode_format import PROMPT_SCHEMA_VERSION, build_episode_segments
from waypoint import encode_arm, decode_arm
from bounds import encode_bounds
from panda_state import observation_state

assets = Path((OUT/'tokenizer_dir.txt').read_text().strip())
for line in (OUT/'tokenizer.sha256').read_text().splitlines():
    digest, file = line.split()
    assert hashlib.sha256((assets/file).read_bytes()).hexdigest() == digest
model = json.loads((assets/'config.json').read_bytes())
vision = model['vision_config']
scale = vision['patch_size'] * vision['spatial_merge_size']
image_tokens = (512//scale)*(384//scale)
assert image_tokens == 192 and model['text_config']['max_position_embeddings']==262144
template = Environment(trim_blocks=True,lstrip_blocks=True).from_string((assets/'chat_template.jinja').read_text())
tokenizer = Tokenizer.from_file(str(assets/'tokenizer.json'))
assert tokenizer.truncation is None and tokenizer.padding is None
image_id = tokenizer.token_to_id('<|image_pad|>')
proc = SimpleNamespace(image_token='<|image_pad|>',apply_chat_template=lambda messages, **kw:template.render(messages=messages,**kw))
cfg = TokenizerConfig(pos_chord_tol_cm=0.5,rot_geodesic_tol_rad=0.10,max_step_pos_cm=8.0,max_step_rot_rad=1.6,max_frames_per_step=30)
long = ['apple_banana','blocks','pear_pot']
def lengths(record):
    parts, trained = build_episode_segments(proc,record,image_tokens_per_frame=image_tokens)
    ids = tokenizer.encode_batch(parts,add_special_tokens=False)
    counts = [len(e.ids) for e in ids]
    assert sum(e.ids.count(image_id) for e in ids) == 384*len(record['turns'])
    assert trained == [0,1]*len(record['turns'])
    return counts

def reference_parity():
    sizes = json.loads((V6/'runner/lengths.json').read_bytes())['episodes']
    trial = set([0,1,2,3,4,5,6,7,8,9,min(sizes,key=lambda r:r['total_tokens'])['episode'],max(sizes,key=lambda r:r['total_tokens'])['episode']])
    with (V6/'server/state_view/all_turns.jsonl').open() as stream:
        for idx,line in enumerate(stream):
            if idx not in trial:
                continue
            rec = json.loads(line)
            counts = lengths(rec)
            assert idx == rec['episode'] == sizes[idx]['episode']
            assert (sum(counts),sum(counts[1::2])) == (sizes[idx]['total_tokens'],sizes[idx]['assistant_tokens']), (idx,counts,sizes[idx])
    print('V6 parity',len(trial),'including extremes',flush=True)

def points(poses, anchors):
    p = poses[:,:3]*100
    q = Rotation.from_rotvec(poses[:,3:6]).as_quat()[:,[3,0,1,2]]
    out = [0]
    for anchor in sorted(anchors):
        while out[-1] < anchor:
            start = out[-1]
            end = start+1
            assert _segment_within_bounds(p,q,start,end,cfg), (start,end,p[start],p[end])
            while end < min(anchor, start + cfg.max_frames_per_step) and _segment_within_bounds(p,q,start,end+1,cfg):
                end += 1
            out.append(end)
    return out

def assistant(act):
    thought=build_kinematic_short_cot(act)
    if thought.startswith('Hold pose') and any(act['arm'].values()):
        thought="Rotate the wrist." if any(act['arm'][k] for k in ('roll','pitch','yaw')) else "Make a small position adjustment."
    return '<think>\n'+thought+'\n</think>\n```json\n'+json.dumps(act)+'\n```'

def read_data(path, index):
    columns=['state','original_nominal_pose','rotation_tolerance','effective_phase','phase','semantic_subtask_index','actions','trajectory_is_tolerance','nominal_episode_index']
    data = pq.read_table(path/'data/chunk-000'/f'episode_{index:06d}.parquet',columns=columns,use_threads=False)
    return {k:np.asarray(v,dtype=float) for k,v in data.to_pydict().items()}

def probe(view,d,poses,description,row):
    n=len(poses)
    grip=d['actions'][:,6]>0
    anchors = {0,n-1}
    for key in ('phase','effective_phase','semantic_subtask_index','rotation_tolerance'):
        anchors.update((np.flatnonzero(np.any(np.diff(d[key].reshape(n,-1),axis=0)!=0,axis=1))+1).tolist())
    anchors.update((np.flatnonzero(np.diff(grip))+1).tolist())
    wp = points(poses,anchors)
    p=poses[0,:3].copy()
    r=Rotation.from_rotvec(poses[0,3:6]).as_matrix()
    turns=[]
    release_turns=[]
    closed=False
    # Retain a terminal turn as a conservative extra state and hold command.
    for a,b in zip(wp,wp[1:]+[wp[-1]],strict=True):
        measured=d['state'][a]
        obs={'position':measured[:3], 'rotation':Rotation.from_rotvec(measured[3:6]).as_matrix(),'fingers':np.repeat(measured[6],2)}
        state=observation_state(SimpleNamespace(_cached_raw=obs,target=SimpleNamespace(position=p,rotation=r),gripper_closed=closed))
        arm=encode_arm(p,r,poses[b,:3],Rotation.from_rotvec(poses[b,3:6]).as_matrix())
        arm={k:int(v) if v==int(v) else v for k,v in arm.items()}
        event=bool(grip[a])!=closed
        closed=bool(grip[a])
        if event and not closed:
            release_turns.append(len(turns)+1)
        act=dict(arm=arm,gripper=dict(width=(-8 if closed else 8) if event else 0))
        p,r=decode_arm(p,r,arm)
        text=assistant(act)
        # Bound values only affect this length probe. The real event-lookahead policy is not set.
        bound=np.clip(d['rotation_tolerance'][a],0,np.pi/6).tolist()
        act['rotation_tolerance']=encode_bounds({'goals':[{'label_phase':'current'}],'bounds':{'current':bound}},0)
        text=text.split('```json\n')[0]+'```json\n'+json.dumps(act)+'\n```'
        turns.append(dict(state=state,assistant=dict(think=text)))
    rec=dict(rule_version=PROMPT_SCHEMA_VERSION,camera_resolution=[512,384],task=description,turns=turns)
    lens=lengths(rec)
    last_prompt=''.join(build_episode_segments(proc,rec)[0][:-1])
    actual=len(tokenizer.encode(last_prompt,add_special_tokens=False).ids)
    return dict(view=view,source='tol' if d['trajectory_is_tolerance'][0] else 'nom',episode=row['id'],task=row['id'].split('/')[0],
                frames=n,anchors=len(anchors),turns=len(wp),images=2*len(wp),train_tokens=sum(lens),
                max_answer=max(lens[1::2]),last_prompt=actual,with_512=actual+512,
                all_answers_512=sum(lens[::2])+512*len(wp),indices=' '.join(map(str,wp)),
                max_user_after_first=max(lens[2::2],default=0),first_user=lens[0],
                last_release_turn=max(release_turns,default=0),last_release_frame=wp[release_turns[-1]-1] if release_turns else -1)

def summary(rows):
    peak=max(rows,key=lambda r:r['train_tokens'])
    return dict(count=len(rows),max_frames=max(r['frames'] for r in rows),max_turns=max(r['turns'] for r in rows),
                max_images=max(r['images'] for r in rows),max_train=peak['train_tokens'],longest=peak['episode'],
                max_with_512=max(r['with_512'] for r in rows),max_all_512=max(r['all_answers_512'] for r in rows),
                max_answer=max(r['max_answer'] for r in rows),over70=sum(r['turns']>70 for r in rows),
                service_over=sum(r['with_512']>65536 for r in rows),over_old=sum(r['train_tokens']>22056 for r in rows),
                serving_stress_over=sum(r['all_answers_512']>65536 for r in rows))

def main():
    reference_parity()
    base=ROOT/'data/lerobot/caozilin'
    nom=base/'tasktol_real_1228_19x20_nom'
    tol=base/'tasktol_real_1228_19x4_tol'
    def meta(p):
        with (p/'meta/source_episodes.csv').open() as f:
            return list(csv.DictReader(f))
    mapping={int(t['nominal_episode_index']):int(t['episode_index']) for t in meta(tol)}
    assert len(mapping)==76
    results=[]
    for i,row in enumerate(meta(nom)):
        assert int(row['episode_index'])==i
        original=read_data(nom,i)
        d=read_data(tol,mapping[i]) if i in mapping else original
        assert np.all(d['nominal_episode_index']==i)
        for key in ('original_nominal_pose','actions','rotation_tolerance'):
            assert np.allclose(d[key],original[key])
        results.append(probe('nominal',d,original['original_nominal_pose'],row['prompt'],row))
        if row['id'].split('/')[0] in long:
            results.append(probe('off_state',d,original['state'][:,:6],row['prompt'],row))
    primary=[r for r in results if r['view']=='nominal']
    assert len(primary)==380 and len(results)==440
    assert sum(r['source']=='tol' for r in primary)==76
    stats={'all':summary(primary)}
    stats['max_16_total']=sum(sorted(r['train_tokens'] for r in primary)[-16:])
    stats['after_turn_70_release']=[(r['episode'],r['last_release_frame'],r['last_release_turn']) for r in primary if r['last_release_turn']>70]
    stats['max_first_user']=max(r['first_user'] for r in results)
    stats['max_later_user']=max(r['max_user_after_first'] for r in results)
    stats['80_turn_simulated_bound']=stats['max_first_user']+79*stats['max_later_user']+80*512
    for view in ('nominal','off_state'):
        for task in long:
            group=[r for r in results if r['view']==view and r['task']==task]
            assert len(group)==20 and sum(r['source']=='tol' for r in group)==4
            stats[view+'_'+task]=summary(group)
    print(json.dumps(stats,indent=2))
    (OUT/'summary.json').write_text(json.dumps(stats,indent=2)+'\n')
    with (OUT/'by_episode.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

if __name__=='__main__':
    main()
