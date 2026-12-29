"""Verify reported cloud values against the common local metric prefix."""
import json
import math
from pathlib import Path

import swanlab

key = Path("swan.id").read_text().strip()
run = swanlab.Api().run("caozilin/openpi-tasktol/" + key)
lines = Path("metrics.jsonl").read_text().splitlines(keepends=True)
rows = [json.loads(line) for line in lines if line.endswith("\n")]
def tag(k):
    return k if "/" in k else "train/"+k
keys = sorted({tag(name) for r in rows for name in r if name!="step"})
points={}
for i in range(0,len(keys),8):
    series=run.metrics(keys=keys[i:i+8],all=True,ignore_timestamp=True)["list"]
    points.update({s["key"]:{v["step"]:v["value"] for v in s["metrics"]} for s in series})
assert set(points)==set(keys), set(keys)-set(points)
n=min(len(rows),*(max(v) for k,v in points.items() if not k.startswith('fixed')))
assert n>0
probes=[]
for i,row in enumerate(rows[:n],1):
    assert row['step']==i
    for k,v in row.items():
        if k=='step': continue
        assert i in points[tag(k)] and math.isclose(points[tag(k)][i],v,rel_tol=1e-5,abs_tol=1e-8),(k,i)
    if 'fixed/first5_mm' in row: probes.append(i)
print(json.dumps(dict(run=key,state=str(run.state),verified_through=n,metrics=len(keys),probes=probes,last=rows[n-1])))
if Path('exit.status').exists() and int(Path('exit.status').read_text())==0:
    assert n==25000 and str(run.state).upper()=='FINISHED'
