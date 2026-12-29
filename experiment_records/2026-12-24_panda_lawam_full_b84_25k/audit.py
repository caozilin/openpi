"""Validate a live prefix, or the final run when invoked with --final."""
import sys, json, math
from pathlib import Path
from recipe import load, lr_at

def read(p):
    return json.loads(Path(p).read_text())

c=load()
final="--final" in sys.argv
ranks=[read(f"rank{r}.json") for r in range(7)]
assert sum(r["local_parameters"] for r in ranks)==c["trainable_parameters"]
for r, info in enumerate(ranks):
    assert info["rank"]==r and info["world"]==7 and "FULL_SHARD" in info["sharding"]
    assert info["ppid"]==int(Path("torchrun.pid").read_text())
    opt=info["optimizer"]
    assert all(opt[k]==v for k,v in c["adamw"].items()) and opt["lr"]==lr_at(c,1)
params=read("params.json")
assert len(params)==1419 and sum(math.prod(v[0]) for v in params.values() if v[2])==c["trainable_parameters"]
first=[tuple(x) for row in read("first_batch.json") for x in row]
assert len(set(first))==84 and sum(x[0] for x in first)==28
rows=[json.loads(x) for x in Path("metrics.jsonl").read_text().splitlines(True) if x.endswith("\n")]
assert rows and (not final or len(rows)==25000)
probes=[]
for i,row in enumerate(rows,1):
    assert all(math.isfinite(v) for v in row.values())
    assert row["step"]==i and math.isclose(row["lr"],lr_at(c,i),rel_tol=1e-10)
    assert row["nominal"]+row["tolerance"]==84
    assert row["tolerance"]==(i*84*33+50)//100-((i-1)*84*33+50)//100
    assert math.isclose((row["flow/xyz"]*3+row["flow/rotation"]*3+row["flow/gripper"])/7,row["loss_flow"],abs_tol=2e-5)
    if "fixed/first5_mm" in row:
        folder=Path("probes")/str(i)
        assert len(list(folder.glob("*.npz")))==len(read(folder/"records.json"))==64
        probes.append(i)
assert probes==[s for s in c["monitor"]["steps"] if s<=len(rows)]
if final:
    assert len(Path("outputs.sha256").read_text().splitlines())==len(c["checkpoints"])
    for step in c["checkpoints"]:
        folder=Path("outputs")/f"step_{step:05d}"
        assert read(folder/"metadata.json")["step"]==step
        assert len((folder/"files.sha256").read_text().splitlines())==9
print(json.dumps(dict(steps=len(rows),probes=probes,trainable=c["trainable_parameters"],
    counts={k:sum(row[k] for row in rows) for k in ("nominal","tolerance")},first=rows[0],last=rows[-1]),allow_nan=False))
