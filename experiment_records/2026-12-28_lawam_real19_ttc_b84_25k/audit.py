import json,math,os
from pathlib import Path
root=Path(os.environ['RUN'])
trial=os.environ['MODE']=='trial'
c=json.loads((root/'config.json').read_text())
rows=[json.loads(line) for line in Path('metrics.jsonl').read_text().splitlines()]
assert len(rows)==(2 if trial else 25000)
assert len(json.loads(Path('first_batch.json').read_text()))==7
for i,row in enumerate(rows,1):
    assert i==row['step'] and row['samples']==i*84
    assert all(math.isfinite(v) for v in row.values())
    assert math.isclose(row['loss_flow']+row['loss_tolerance']+.1*(row['loss_perceptual']+row['loss_distill']),
                        row['total_loss'],rel_tol=1e-5)
    assert row['nominal_samples']+row['tolerance_samples']==84
    assert math.isclose(row['ttc/alpha'],1 if trial and i==2 else min(1,max(0,(i-1-5000)/10000)),abs_tol=1e-6)
probes=[r['step'] for r in rows if 'fixed/first5_mm' in r]
assert probes==([2] if trial else c['monitor']['steps'])
for i in probes:
    assert len(json.loads(Path(f'probes/{i:05d}.json').read_text()))==114
saves=[2] if trial else c['checkpoints']
for i in saves:
    p=Path(f'outputs/step_{i:05d}')
    assert json.loads((p/'metadata.json').read_text())['step']==i
    assert (p/'files.sha256').is_file()
    assert len(list((Path(os.environ['OPTROOT'])/os.environ['MODE']/p.name).glob('rank*.pt')))==7
nt=sum(r['tolerance_samples'] for r in rows)
assert nt==(len(rows)*84*33+50)//100
print(json.dumps(dict(steps=len(rows),tolerance_samples=nt,checkpoints=saves,probes=probes,
                      peak_mib=max(r['peak_mib'] for r in rows),retries=rows[-1]['retries'])))
