from build import HERE,DST,VIEW,sha,read,save,ROOT
import json
from pathlib import Path
server='/root/czl/runs/real19_pair_ttc_20261228/spar'
old=HERE.parent/'2026-12-24_spar_panda16_v6_tol800/runner'
basis=read(old/'training_request.json')
audit=read(VIEW/'final_audit.json')
assert len(audit['receipts'])==380 and sha(VIEW/'all_turns.jsonl')==read(HERE/'audit.json')['labels']==audit['labels_sha256']
assert sum(len(e['rgb'][0])+len(e['rgb'][1]) for e in read(HERE/'pixels.json'))==19184
conf=dict(experiment='TaskTol_real_1228_19x20_SPAR_state_v6_tol_6733_full_8xA800_bs16_800',kind='spar',batch=16,
    microbatch_per_gpu=1,gradient_accumulation_steps=2,expected_device_count=8,seed=42,model='SPAR-9B-CoSFT',fsdp_devices=8,
    num_train_steps=800,save_interval=100,sampling_percent=[67,33],optimizer='AdamW FP32, clip 1, wd 0, betas 0.9/0.999',
    lr_schedule=dict(language=2e-6,vision=5e-7,warmup=67,decay='cosine',minimum_ratio=.1))
save(DST/'effective-config.json',conf)
meta={k:basis[k] for k in ('base','base_revision','base_local_path','base_safetensors_sha256')}
req=dict(**meta,**conf,dataset_remote_path=server+'/state_view',labels_sha256=audit['labels_sha256'],
    plan_sha256=sha(DST/'plan.json'),prompt_schema=json.loads((VIEW/'all_turns.jsonl').read_text().splitlines()[0])['rule_version'],
    sources=[304,76],draws=[8576,4224],epochs=None,turns=9592,method='full',dtype='BF16, FP32 master',fsdp_version=2,
    geometry='OFF measured TCP at original frame a to OFF measured TCP at b. Accumulate decoded deltas from previous nominal.',
    events='Original gripper commands on frame a. Grasp predicts EXEC, release predicts next APP or strict zeros.',
    observation='Matched original RGB, measured TCP, finger width. The 76 paired real replays replace observations only.',
    bounds='1228 v2, negative then positive, rx/ry/rz, nonnegative radii, floor 0.01 rad',max_turns=66,
    max_tokens=46015,activation_checkpoint_group=3,retain_inference=[500,600,700,800],restart='single latest verified 8-shard FP32 cache, volatile',
    protocol='no real robot execution',preflight='ordinary, longest 16, ordinary; discarded')
save(DST/'training_request.json',req)
files=[*sorted((DST/'code').glob('*.py')),*sorted(DST.glob('*.sh')), *sorted(DST.glob('*.json')),VIEW/'final_audit.json',VIEW/'all_turns.jsonl']
assert not (DST/'core.sha256').exists()
(DST/'core.sha256').write_text(''.join(f'{sha(f)}  {f.relative_to(DST)}\n' for f in files)+''.join(k+'  '+basis['base_local_path']+'/'+name+'\n' for k,name in [s.split() for s in (HERE.parent/'2026-12-28_real19_spar_context/tokenizer.sha256').read_text().splitlines()]))
(DST/'data.sha256').write_text(''.join(r['sha256']+'  state_view/'+r['path']+'\n' for r in audit['receipts']))
(HERE/'source.sha256').write_text(''.join(f'{sha(p)}  {p}\n' for p in [HERE/x for x in ('build.py','build.sh','audit.py','audit.json','labels.json','pixels.json','sync_view.py','freeze.py','runner/core.sha256','runner/data.sha256')]+[ROOT/'examples/spar_tasktol/serve_real.py',HERE.parent/'2026-12-28_real19_spar_context/check_context.py',ROOT.parent/'spar/spar/data_engine/robodesk.py',ROOT.parent/'spar/spar/data_engine/tokenization.py',ROOT.parent/'spar/spar/data_engine/conversation.py']))
print(sha(DST/'training_request.json'),sha(DST/'core.sha256'),sha(DST/'data.sha256'))
