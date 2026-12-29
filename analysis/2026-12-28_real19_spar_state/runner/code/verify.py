from pathlib import Path
import json,hashlib,os,sys,subprocess
from collections import Counter
from sampler import build_step_plan
root=Path(__file__).resolve().parents[1]
def obj(p):return json.loads(p.read_text())
def sha(p):return subprocess.check_output(['sha256sum',p],text=True).split()[0]
cfg=obj(root/'training_request.json')
def audit():
    data=root/'state_view'
    records=list(map(json.loads,(data/'all_turns.jsonl').read_bytes().splitlines()))
    assert len(records)==380 and len(set((r['task_id'],r['seed']) for r in records))==380
    assert obj(root/'plan.json')==build_step_plan(dict(enumerate(records)),800,8,2,42)
    assert sha(root/'plan.json')==cfg['plan_sha256'] and sha(data/'all_turns.jsonl')==cfg['labels_sha256']
    assert sha(Path(cfg['base_local_path'])/'model.safetensors')==cfg['base_safetensors_sha256']
    audit=obj(data/'final_audit.json')
    assert audit['labels_sha256']==cfg['labels_sha256'] and len(audit['receipts'])==380
    totals=Counter()
    for i,(r,rec) in enumerate(zip(records,audit['receipts'])):
        path=data/rec['path']
        assert r['episode']==rec['episode']==i and r['parquet']==rec['path']
        assert path.resolve()==path and path.stat().st_size==rec['bytes']
        totals[r['observation_source']]+=len(r['turns'])
    assert totals=={0:7590,1:2002}
    print('INPUTS VERIFIED',len(records),totals,flush=True)
def pair():
    for job in ('original','tokens'):
        d=root.parent/job
        assert int((d/'train.exit').read_text())==0
        config=obj(d/'effective-config.json')
        assert config['num_train_steps']==15000
        assert obj(d/'complete-15000.json')['step']==15000
        for step in (9000,12000,15000):
            folder=d/'weights'/str(step)
            rec=obj(folder/'receipt.json')
            assert rec['verified'] and rec['step']==step and (folder/'changed.bin').stat().st_size==rec['bytes']
    print('BOTH PI05 JOBS FINISHED WITH ALL SIX EXPORTS',flush=True)
def final():
    metrics=list(map(json.loads,(root/'metrics.jsonl').read_bytes().splitlines()))
    assert [x['step'] for x in metrics]==list(range(1,801))
    assert sum(x['tolerance_episodes'] for x in metrics)==4224
    assert sum(x['nominal_episodes'] for x in metrics)==8576
    for s in range(100,801,100):
        assert obj(root/f'committed_{s}.json')['step']==s
        info=obj(root/f'archived_{s}.json')
        p=root/'weights'/f'step_{s:04}.delta.zst'
        assert info['roundtrip_verified'] and info['step']==s and info['base_sha256']==cfg['base_safetensors_sha256']
        if s<=400:assert not p.exists()
        else:assert sha(p)==info['archive_sha256'] and p.stat().st_size==info['bytes']
    assert obj(root/"restart/live.json")["step"]==800
    print('SPAR COMPLETE AND ARCHIVES VERIFIED',flush=True)
{'inputs':audit,'pair':pair,'final':final}[sys.argv[1]]()
