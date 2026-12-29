import json,math,statistics
from pathlib import Path
R=Path(__file__).resolve().parent.parent/'runner'
S=R.parent.parent/'2026-12-28_real19_pair_ttc/server/spar'
lens=json.loads((R/'lengths.json').read_bytes())['episodes']
plan=json.loads((R/'plan.json').read_bytes())
obs=list(map(json.loads,(R/'state_view/all_turns.jsonl').read_bytes().splitlines()))
def chk(r,ids):
    assert len(set(ids))==16 and len(ids)==16
    assert all(math.isfinite(r[k]) for k in ('loss','grad_norm','peak_alloc_MiB','step_seconds'))
    assert r["episode_ids"]==ids
    assert r["global_true_tokens"]==sum(lens[k]["total_tokens"] for k in ids)
    assert r["global_supervised_tokens"]==sum(lens[k]["assistant_tokens"] for k in ids)
    assert r["tolerance_episodes"]==sum(obs[k]["observation_source"] for k in ids)
    assert r["nominal_episodes"]+r["tolerance_episodes"]==16
    if r['step']<=2:assert len(r['groups'])==5 and all(math.isfinite(v) and v>0 for v in r['groups'].values())
import re
raw=(S/'preflight.log').read_text()
pr=[json.JSONDecoder().raw_decode(raw,hit.start())[0] for hit in re.finditer(r'\{"step": ',raw)]
assert raw.count('MOMENTS_VERIFIED')==8 and raw.count('9409813744')>=8
assert raw.count('UPDATE')==3 and 'Traceback' not in raw
assert len(pr)==3 and (S/'preflight.exit').read_text().strip()=='0'
longest=sorted(range(380),key=lambda i:lens[i]['total_tokens'],reverse=True)[:16]
for i,r in enumerate(pr):
    assert r['step']==i+1
    chk(r,sum(plan[0],[]) if i!=1 else sum([[longest[j+8],longest[j]] for j in range(8)],[]))
    print('preflight',i+1,r['loss'],r['grad_norm'],r['global_true_tokens'],r['peak_alloc_MiB'],r['peak_reserved_MiB'],r['step_seconds'])
print('stress max length',max(lens[k]['total_tokens'] for k in longest))
if (S/'metrics.jsonl').exists():
    rows=list(map(json.loads,(S/'metrics.jsonl').read_text().splitlines()))
    for i,r in enumerate(rows):
        assert r['step']==i+1
        chk(r,sum(plan[i],[]))
    print('Train',len(rows),'nominal/tol',sum(r['nominal_episodes'] for r in rows),sum(r['tolerance_episodes'] for r in rows),'mean seconds', statistics.mean(r["step_seconds"] for r in rows))
    for l in (S/'swan/cloud-recheck.log').read_text().strip().splitlines()[-2:]:
        _,k,n,i,v=l.split()
        assert k in ('loss','grad_norm') and n==i and math.isclose(rows[int(i)-1][k],float(v),rel_tol=1e-7)
        print('cloud match',k,i,v)
    for r in rows[:5]:
        print(r["step"],r["loss"],r["grad_norm"],r["peak_alloc_MiB"],r["peak_reserved_MiB"],max(lens[k]["total_tokens"] for k in r["episode_ids"]), r.get('rank0_park_bytes',0),r.get('rank0_park_seconds',0)+r.get('rank0_unpark_seconds',0),r["elapsed_seconds"])
