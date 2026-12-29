"""Handoff at explicit clean segment exits. Keep every submitted rollout, including failures."""
from concurrent.futures import ThreadPoolExecutor
import gzip
import random
import tempfile
from contextlib import ExitStack
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess as sp
import sys
from pack import unpack, sha as file_sha
import time
import urllib.request

here=Path(__file__).resolve().parent
root=here.parent
python="/root/envs/rsibench-vllm/bin/python"
read=lambda f:json.loads(f.read_bytes())
sha=lambda f:sha256(f.read_bytes()).hexdigest()
cfg=read(root/"training_request.json")
p=read(here/"protocol.json")
expected=read(root/"expected.json")
schedule=p
steps=schedule["eval_steps"]
http=urllib.request.build_opener(urllib.request.ProxyHandler({}))


def save(f,d):
    f.parent.mkdir(exist_ok=True,parents=True)
    tmp=f.with_suffix(".pending")
    tmp.write_text(json.dumps(d,indent=2,allow_nan=False))
    tmp.replace(f)


def state(phase,step,**kw):
    d=dict(phase=phase,step=step,time=time.time(),**kw)
    save(root/"status.json",d)
    print(time.strftime("%F %T"),d,flush=True)


def idle():
    for _ in range(240):
        text=sp.check_output(["nvidia-smi","--query-gpu=index,memory.used,utilization.gpu",
                              "--format=csv,noheader,nounits"],text=True,timeout=20)
        rows=[list(map(int,s.split(","))) for s in text.splitlines()]
        if len(rows)==8 and all(m<500 and u==0 for i,m,u in rows):return
        time.sleep(5)
    raise RuntimeError("GPUs occupied, no other job will be stopped")


def verify():
    sp.run(["sha256sum","-c","--quiet","frozen.sha256","core.sha256"],cwd=root,check=True)
    sp.run(["sha256sum","-c","--quiet","screen.sha256"],cwd=here,check=True)
    assert sha(here/"protocol.json")==cfg["protocol_sha256"]
    assert steps==cfg["eval_steps"]==list(range(100,801,100))
    assert p["tolerance_mode"]==cfg["eval_tolerance"]=="policy-predicted"
    assert p["predict_tolerance"] and p["ema_alpha"]==cfg["ema_alpha"]==.25 and p["predicted_tolerance_bounds_only"]
    assert p["save_video"] and p["temperature"]==0 and p["measured_state_input"] and p["nominal_reference_input"]
    assert p["labels_sha256"]==cfg["labels_sha256"] and p["model_schema"]==cfg["prompt_schema"]
    assert sha(root/"code/waypoint.py")==p["executor_sha256"]
    assert sha(root/"all_cases.json")==cfg["full_eval_cases_sha256"]
    assert sha(root/"splits.json")==p["splits_sha256"]
    splits=read(root/"splits.json")
    tasks=p["screen_tasks"]
    seeds=p["reference_seeds"]
    assert seeds==random.Random(20261205).sample(range(100000,1000000),50)
    cases=p["cases"]
    pairs=[(c["task"],c["seed"]) for c in cases]
    assert len(pairs)==len(set(pairs))==1600 and len(tasks)==4
    for j,k in enumerate(("nominal_screen","tolerance")):
        assert pairs[40*j:40*j+40]==[(t,i) for t in tasks for i in splits[t][k]]
        for task in tasks:
            assert len(set(splits[task][k]))==10
            assert set(splits[task]["nominal_screen"])<=set(splits[task]["nominal"])
            assert set(splits[task]["nominal"]).isdisjoint(splits[task]["tolerance"])
    assert sorted(cases[:80]+cases[120:840],key=lambda c:c["episode"])==read(root/'all_cases.json')
    assert pairs[80:120]==[(t,i) for t in tasks for i in seeds[:10]]
    assert set(pairs[80:120]+pairs[840:])=={(t,i) for t in splits for i in seeds}
    assert cfg["eval_cases_sha256"]==sha(root/"cases.json") and cases[:120]==read(root/"cases.json")
    assert sha(Path(p["backend"])/"tasktol/benchmark/environment.py")=="b81bc83b42080d6a41167336e019f6003c4ca840b1156466e8b8650f4dfe541a"

def check_metrics(stop=None):
    if stop is None and not (root/"metrics.jsonl").exists():return 0
    raw=(root/"metrics.jsonl").read_bytes().splitlines(keepends=True)
    rows=[json.loads(line) for line in raw if line.endswith(b"\n")]
    if stop is not None: assert len(rows)==len(raw)==stop
    for i,r in enumerate(rows):
        assert all(r[k]==v for k,v in expected[i].items()),(i+1,r,expected[i])
        assert all(math.isfinite(r[f]) for f in ("loss","grad_norm","step_seconds"))
    return len(rows)


def verify_ckpt(step):
    assert step in steps and (root/f"train_{step}.ok").stat().st_size>0
    ck=root/f"ckpt_{step}"
    r=read(root/f"receipt_{step}.json")
    assert read(ck/"merge_receipt.json")==r and r["step"]==step
    assert r["mode"]==cfg["mode"]=="full" and r["params"]==cfg["expected_total_trainable_params"]==9409813744
    assert r["tensors"]==760 and r["base_sha256"]==cfg["base_safetensors_sha256"]
    assert all(r[k]==cfg[k] for k in ("plan_sha256","labels_sha256","prompt_schema"))
    return ck,r["checkpoint_sha256"]


def submitted(folder,i,step,weights):
    f=folder/f"case_{i:02d}.json.gz"
    if not f.exists():return None
    with gzip.open(f,"rt") as h: d=json.load(h)
    assert d["index"]==i and d["case"]==p["cases"][i] and d["step"]==step
    assert d["reset_rgb_sha256"]==d["case"]["reset_rgb_sha256"] and d["checkpoint_sha256"]==weights
    assert d["protocol_sha256"]==sha(here/"protocol.json") and d["tolerance_mode"]==p["tolerance_mode"]
    assert len(d["rollout"])==d["result"]["frames"]<=p["max_ticks"]
    assert 0<len(d["turns"])<=p["max_turns"]
    for t in d["turns"]:
        assert t["response"]["checkpoint_step"]==step and t["response"]["prompt_schema"]==cfg["prompt_schema"]
    cursor=0
    for j,t in enumerate(d["turns"]):
        assert t["start"]==cursor
        cursor=t["end"]
        if d["invalid_action"] and j+1==len(d["turns"]):
            assert t["start"]==cursor and not d["result"]["success"]
            continue
        assert t["start"]<cursor
        if j+1<len(d["turns"]):assert d["rollout"][cursor-1]["waypoint_end"]["ready"]
        for frame in d["rollout"][t["start"]:cursor]:
            q=frame["policy_task_tolerance_prediction"]
            assert q["descriptor_filter"]["alpha"]==.25 and frame["tolerance"]["mode"]=="policy-predicted"
            assert all(abs(a-b)<1e-12 for a,b in zip(q["rotation_tolerance_rad_raw"],t["clipped_prediction"],strict=True))
    assert cursor==len(d["rollout"])
    assert d["turns"][0]["state"]==d["case"]["reset_state"]
    assert all(set(t["state"])==set(d["case"]["reset_state"]) for t in d["turns"])
    v=d["video"]
    assert v["frames"]==len(d["rollout"])+1 and v["fps"]==10 and v["initial_frame"]
    assert Path(v["file"]).name==v["file"] and sha(folder/v["file"])==v["sha256"]
    r=d["result"]
    return dict(index=i,task=d["case"]["task"],seed=d["case"]["seed"],success=bool(r["success"]),
                reason=r["termination_reason"],frames=r["frames"],turns=len(d["turns"]),
                attempt=d["attempt"],file=f.name,sha256=sha(f),video=v["file"],video_sha256=v["sha256"])


def shutdown(proc):
    # Only new private sessions launched by this attempt.
    try:
        os.killpg(proc.pid,signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=25)
    except sp.TimeoutExpired:
        os.killpg(proc.pid,signal.SIGKILL)
        proc.wait(timeout=20)


def serve(step,folder,weights,model,workers,util,attempt,missing):
    procs={}
    def launch(g):
        port=p["ports"][g]
        with socket.socket() as sk:
            sk.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
            sk.bind(("127.0.0.1",port))
        cache=root/"eval_cache"/f"gpu{g}"
        cache.mkdir(exist_ok=True,parents=True)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g),PYTHONPATH=str(root/"code"),VLLM_USE_FLASHINFER_SAMPLER="0",
                 VLLM_USE_V2_MODEL_RUNNER="0",VLLM_NO_USAGE_STATS="1",HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false",
                 XDG_CACHE_HOME=str(cache),TRITON_CACHE_DIR=str(cache/"triton"),OMP_NUM_THREADS="1")
        cmd=[python,"-u",str(root/"code/inference/serve_async.py"),"--model",str(model),"--port",str(port),
             "--max-num-seqs",str(workers),"--gpu-util",str(util),"--kv-dtype","auto","--mm-uuids",
             "--max-model-len",str(p["max_model_len"]),"--max-new-tokens",str(p["max_new_tokens"]),
             "--spec-method","none","--checkpoint-step",str(step)]
        with (attempt/f"gpu{g}.log").open("ab") as log:
            procs[g]=sp.Popen(cmd,env=env,stdout=log,stderr=sp.STDOUT,start_new_session=True,cwd=attempt)
    def worker(g):
        for start in range(0,len(todo[g]),workers):
            batch=todo[g][start:start+workers]
            def run(i):
                with (attempt/f"case_{i:02d}.log").open("ab") as log:
                    sp.run(["bash",str(here/"sim.sh"),str(i),str(step),str(p["ports"][g]),str(folder),
                            attempt.name,weights],stdout=log,stderr=sp.STDOUT,timeout=2400,check=True)
                assert submitted(folder,i,step,weights)
            with ThreadPoolExecutor(workers) as clients:
                list(clients.map(run,batch))
    todo={g:[i for i in missing if i%8==g] for g in p["gpus"]}
    active=[g for g in todo if todo[g]]
    try:
        for g in active: launch(g)
        waiting=set(active)
        deadline=time.monotonic()+900
        while waiting:
            assert all(pr.poll() is None for pr in procs.values()),"vLLM exited"
            if time.monotonic()>deadline: raise TimeoutError("vLLM startup")
            for g in list(waiting):
                try:
                    with http.open(f"http://127.0.0.1:{p['ports'][g]}/health",timeout=2) as r: status=json.load(r)
                except (OSError,TimeoutError):continue
                assert status["ready"] and status["checkpoint_step"]==step and status["prompt_schema"]==p["model_schema"]
                assert status["max_batch"]==workers and status["mm_uuids"]
                save(attempt/f"health_{g}.json",status)
                waiting.remove(g)
            if waiting: time.sleep(3)
        state("rollouts",step,attempt=attempt.name,missing=len(missing),batch=workers)
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(worker,active))
    finally:
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(shutdown,procs.values()))


groups=("nominal","tolerance","random")
reuse={"dataset":list(range(80)),"random":list(range(80,120))}
new={"dataset":list(range(120,840)),"random":list(range(840,1600))}
def commit(f,d):
    if f.exists():assert read(f)==d,f
    else:save(f,d)
def summarize(folder,step,weights):
    rows=[submitted(folder,i,step,weights) for i in range(120)]
    assert all(rows) and len(list(folder.glob("case_*.json.gz")))==120
    scores={};by_task={}
    for j,k in enumerate(groups):
        part=rows[40*j:40*j+40]
        by_task[k]={}
        for task in p["screen_tasks"]:
            vals=[r["success"] for r in part if r["task"]==task]
            assert len(vals)==10
            by_task[k][task]=sum(vals)
        scores[k]=sum(by_task[k].values())
    summary=dict(step=step,tolerance_mode=p["tolerance_mode"],ema_alpha=.25,predict_tolerance=True,scores=scores,
                 episodes=120,per_group=40,successes_per_task=by_task,checkpoint_sha256=weights,protocol_sha256=sha(here/"protocol.json"))
    commit(folder/"scores.json",summary)
    commit(folder/"summary.json",dict(summary,cases=rows))
    state("evaluated",step,scores=scores)
    return scores


def evaluate(step,full=None):
    verify()
    ck,weights=verify_ckpt(step)
    folder=root/(full+"_full" if full else "eval")/f"step_{step}"
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/"summary.json").exists():
        if full:return full_summary(folder,step,weights,full)
        summarize(folder,step,weights)
        return
    idle()
    state("checking_full_weights",step)
    with ExitStack() as stack:
        target=ck
        model=target/"model.safetensors"
        if not model.is_file():
            info=read(root/f"archived_{step}.json")
            assert info["roundtrip_verified"] and info["checkpoint_sha256"]==weights and info["step"]==step
            archive=Path(info["archive"])
            assert file_sha(archive)==info["archive_sha256"]
            base=Path(cfg["base_local_path"])/"model.safetensors"
            assert file_sha(base)==info["base_sha256"]==cfg["base_safetensors_sha256"]
            parent=Path(schedule["restore_parent"])
            assert parent==Path("/dev/shm/czl") and shutil.disk_usage(parent).free>base.stat().st_size+8*1024**3
            target=Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=f"spar_p16_ft_restore_{step}_",dir=parent)))
            for f in ck.iterdir():
                if f.is_file() and f.name!="model.safetensors":
                    (target/f.name).symlink_to(f.resolve())
            model=target/"model.safetensors"
            state("restoring_archived_checkpoint",step,checkpoint_sha256=weights)
            unpack(base,archive,weights,model)
        assert model.is_file() and not model.is_symlink() and file_sha(model)==weights
        save(folder/"merge_receipt.json",read(target/"merge_receipt.json"))
        for count,(workers,util) in enumerate(p["ladder"]):
            missing=[i for i in (new[full] if full else range(120)) if not submitted(folder,i,step,weights)]
            if not missing: break
            idle()
            attempt=folder/f"attempt_{time.time_ns()}"
            attempt.mkdir()
            save(attempt/"request.json",dict(step=step,batch=workers,util=util,missing=missing,checkpoint_sha256=weights))
            try:
                serve(step,folder,weights,target,workers,util,attempt,missing)
            except Exception as e:
                save(attempt/"infrastructure_error.json",dict(error=repr(e),timestamp=time.time()))
                if count==len(p["ladder"])-1:raise
            idle()
        if full:return full_summary(folder,step,weights,full)
        summarize(folder,step,weights)

def winner(scores):
    assert set(scores)=={str(s) for s in steps}
    return max(steps,key=lambda step:(scores[str(step)],step))


def full_summary(folder,step,weights,split):
    shared=root/"eval"/f"step_{step}"
    old=read(shared/"summary.json")
    assert old["checkpoint_sha256"]==weights and old["protocol_sha256"]==sha(here/"protocol.json")
    assert len(old["cases"])==120 and len(list(folder.glob("case_*.json.gz")))==len(new[split])
    rows=[]
    for i in reuse[split]+new[split]:
        source=shared if i<120 else folder
        row=submitted(source,i,step,weights)
        assert row is not None
        if i<120:assert row==old["cases"][i]
        record=dict(row,source="screen" if i<120 else "extension")
        for k in ("file","video"): record[k]=str((source/row[k]).relative_to(root))
        rows.append(record)
    assert len(rows)==len({(z["task"],z["seed"]) for z in rows})==800
    counts={};extra={}
    for task in sorted(set(z["task"] for z in rows)):
        group=[z for z in rows if z["task"]==task]
        assert len(group)==50 and {z["seed"] for z in group}==set(p["reference_seeds"] if split=="random" else range(50))
        counts[task]=sum(z["success"] for z in group)
        add=[z for z in group if z["source"]=="extension"]
        extra[task]=dict(successes=sum(z["success"] for z in add),episodes=len(add))
    assert len(counts)==16
    summary=dict(step=step,split=split,episodes=800,reused=len(reuse[split]),additional=len(new[split]),
                 successes=sum(counts.values()),successes_per_task=counts,extension_per_task=extra,
                 extension_successes=sum(v["successes"] for v in extra.values()),
                 checkpoint_sha256=weights,protocol_sha256=sha(here/"protocol.json"),
                 tolerance_mode=p["tolerance_mode"],ema_alpha=.25,predict_tolerance=True)
    commit(folder/"summary.json",dict(summary,cases=rows))
    commit(root/(split+"_final_summary.json"),summary)
    return summary

def main():
    verify()
    if sys.argv[1]!="final":
        step=int(sys.argv[1])
        check_metrics(step)
        evaluate(step)
        return
    check_metrics(800)
    scores={k:{} for k in groups}
    hashes={}
    for step in steps:
        ck,weights=verify_ckpt(step)
        hashes[str(step)]=weights
        result=summarize(root/"eval"/f"step_{step}",step,weights)
        for k in groups:scores[k][str(step)]=result[k]
    chosen={"dataset":winner(scores["nominal"]),"random":winner(scores["random"])}
    selection=dict(scores=scores,best=chosen,criterion=dict(dataset="nominal",random="random"),
                   tie_break="higher_step",diagnostic_only="tolerance",weights=hashes,screen_per_group=40,protocol_sha256=sha(here/"protocol.json"))
    commit(root/"selection.json",selection)
    results={}
    for split,step in chosen.items():
        state("extension",step,split=split,reuse=len(reuse[split]),additional=len(new[split]))
        summary=evaluate(step,full=split)
        assert summary["checkpoint_sha256"]==hashes[str(step)]
        used=sum(scores[k][str(step)] for k in (["nominal","tolerance"] if split=="dataset" else ["random"]))
        assert used+summary["extension_successes"]==summary["successes"]
        results[split]=summary
    commit(root/"final_summary.json",dict(selection=selection,results=results,unique_model_rollouts=2440))
    state("complete",800,chosen=chosen,scores={k:r["successes"] for k,r in results.items()})

if __name__=="__main__":
    if "--check" in sys.argv:
        verify()
        assert winner({str(k):int(k in [200,700]) for k in steps})==700
        print("Verified 8 x 120 screens and 720 + 760 extensions",check_metrics())
    else:
        try:main()
        except Exception as e:
            state("infrastructure_error",None,error=repr(e))
            raise
