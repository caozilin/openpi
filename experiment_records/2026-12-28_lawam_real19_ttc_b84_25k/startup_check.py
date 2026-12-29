"""Check the captured immutable prefix of the live run."""
import json, math, hashlib, statistics
from pathlib import Path
import recipe
base=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
config=recipe.load()
folder=base/'startup'/'production'
trial=folder.parent/'trial'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for line in (base/'request.sha256').read_text().splitlines():
    h,k=line.split()
    assert sha(base/k)==h
assert read(trial/'final_audit.json')['steps']==2
assert sha(base/'request.sha256')==read(trial/'outputs/step_00002/metadata.json')['request_sha256']
assert sha(folder/'first_batch.json')==sha(trial/'first_batch.json')
samples=read(folder/'first_batch.json')
assert len(samples)==7 and all(len(row)==12 for row in samples)
flat=[tuple(s) for r in samples for s in r]
assert len(set(flat))==84
assert sum(t[0] for t in flat)==28
ranks=[read(folder/f'rank{i}.json') for i in range(7)]
for i,r in enumerate(ranks):
    assert r['rank']==i and r['world']==7 and r['ppid']==int((folder/'torchrun.pid').read_text())
    assert r['sharding'].endswith('FULL_SHARD') and r['optimizer']==config['adamw']
    assert r['groups']==ranks[0]['groups']
total=sum(r['local_parameters'] for r in ranks)
assert total==config['base_trainable_parameters']+ranks[0]['groups']['tol']
cloud=read(folder/"startup/cloud.json")
assert cloud['run']==(folder/'swan.id').read_text().strip() and cloud['verified_through']>=2
metrics=[json.loads(s) for s in (folder/"startup/prefix.jsonl").read_text().splitlines()]
for step,r in enumerate(metrics,1):
    assert step==r['step'] and all(math.isfinite(v) for v in r.values())
    assert math.isclose(r['lr'],recipe.lr_at(config,step)) and r['tol_grad_norm']>0
    assert math.isclose(r['tolerance_lr'],config['tolerance_lr']*step/config['warmup'])
    assert math.isclose(r['total_loss'],r['loss_flow']+r['loss_tolerance']+.1*(r['loss_perceptual']+r['loss_distill']),rel_tol=1e-5)
    assert r['ttc/alpha']==0
assert sum(r['tolerance_samples'] for r in metrics)==(len(metrics)*84*33+50)//100
assert len(read(folder/'probes/00001.json'))==114
assert cloud['last']==metrics[cloud['verified_through']-1]
print(json.dumps(dict(through=len(metrics),params=total,head=ranks[0]['groups']['tol'],cloud=cloud['verified_through'],
      keys=cloud['metrics'],median_seconds=statistics.median(r['seconds'] for r in metrics[1:] if 'fixed/first5_mm' not in r),
      peak_MiB=max(r['peak_mib'] for r in metrics),retries=metrics[-1]['retries'],first_batch_unique=84,
      source_samples=[sum(r[s+'_samples'] for r in metrics) for s in ['nominal','tolerance']]),indent=2))
