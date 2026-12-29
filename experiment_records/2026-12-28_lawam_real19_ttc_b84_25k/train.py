"""Seven-way full-shard Panda Action7 fine-tuning. One optimizer update per batch."""
import datetime
import gc
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy
from torch.distributed.fsdp.wrap import ModuleWrapPolicy
from torch.utils.data import DataLoader

import recipe
from sampler import PandaWindows, quota

root = Path(os.environ["RUN"])
c = recipe.load()
rank = int(os.environ["LOCAL_RANK"])
world = int(os.environ["WORLD_SIZE"])
device = torch.device("cuda", rank)


def save_json(path, value):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(value, allow_nan=False, indent=2))
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def all_objects(obj):
    result = [None] * world
    dist.all_gather_object(result, obj)
    return result


from panda_data import episode, sample
from lawam_tasktol import ttc
from lawam_tasktol.train import wrap
from lawam_tasktol.dual_flow import H, LIMIT, ORDER
from lawam_tasktol.panda import collate_batch,read
from lawam_tasktol.policy import TaskTolPolicy, FORMAT, predict
from functools import lru_cache
import shutil

trial=os.environ["MODE"]=="trial"
work=Path(os.environ["WORK"])
optroot=Path(os.environ["OPTROOT"])/work.name
stats=read("stats.json")
rows=read("episodes.json")


def save_checkpoint(step,replica,optimizer):
    name=f"step_{step:05d}.partial"
    out=work/"outputs"/name
    shards=optroot/name
    if rank==0:
        out.mkdir()
        shards.mkdir()
    dist.barrier()
    path=shards/f"rank{rank}.pt"
    state=optimizer.state_dict()
    state["state"]={i:{k:(v.detach().cpu() if torch.is_tensor(v) else v) for k,v in obj.items()}
                    for i,obj in state["state"].items()}
    torch.save(dict(step=step,rank=rank,world=world,optimizer=state,cpu_rng=torch.get_rng_state(),
                    gpu_rng=torch.cuda.get_rng_state(),python_rng=random.getstate(),
                    stream_step=step,workers=c["workers"],request=digest(root/"request.sha256")),path)
    del state
    loaded=torch.load(path,map_location="cpu",weights_only=True,mmap=True)
    assert loaded["step"]==step and loaded["rank"]==rank
    assert len(loaded["optimizer"]["state"])==len(optimizer.state)
    for obj in loaded["optimizer"]["state"].values():
        assert int(obj["step"])==step and all(torch.isfinite(x).all() for x in obj.values() if torch.is_tensor(x))
    del loaded
    reports=all_objects((path.name,digest(path)))
    if rank==0:
        (shards/"files.sha256").write_text("".join(f"{h}  {k}\n" for k,h in reports))
        weights={k:v.detach() for k,v in replica.base.named_parameters()}
        assert len(weights)==1419
        torch.save(weights,out/"action7.pt")
        dual=replica.dual.state_dict()
        torch.save(dict(format=FORMAT,order=ORDER,limit=LIMIT,horizon=H,step=step,frozen=False,
                        ttc=ttc.protocol() if trial or ttc.schedule(step-1,c["max_steps"])[0]>0 else None,
                        parent_sha256=(root/"base.sha256").read_text().splitlines()[-1].split()[0],
                        dual=dual),out/"tolerance.pt")
        for file,expected in [("action7.pt",weights),("tolerance.pt",dual)]:
            v=torch.load(out/file,map_location="cpu",weights_only=True,mmap=True)
            if file=="tolerance.pt":
                v=v["dual"]
            assert expected.keys()==v.keys()
            for k,x in expected.items():
                assert torch.isfinite(v[k]).all() and torch.equal(x,v[k])
            del v
        for f in ("config.json","stats.json"):
            shutil.copyfile(root/f,out/f)
        save_json(out/"metadata.json",dict(step=step,workers=c["workers"],trial=trial,
                  request_sha256=digest(root/"request.sha256"),shards=str(shards.with_suffix("")),
                  shards_manifest=digest(shards/"files.sha256")))
        sums="".join(f"{digest(p)}  {p.name}\n" for p in sorted(out.iterdir()))
        (out/"files.sha256").write_text(sums)
        shards.rename(shards.with_suffix(""))
        target=out.with_suffix("")
        out.rename(target)
        with (work/"outputs.sha256").open("a") as fp:
            print(digest(target/"files.sha256")," outputs/"+target.name+"/files.sha256",file=fp)
        print("CHECKPOINT",step,flush=True)
    dist.barrier()


@lru_cache(maxsize=1)
def examples():
    result=[]
    for idx in read("probes.json")[rank::world]:
        row=rows[idx]
        data=episode(row,stats)
        n=row["frames"]-8
        for k in (n//6,n//2,5*n//6):
            s=sample(row,data,k)
            example=dict(primary_image=[s["primary_videos"][0,0].permute(1,2,0).contiguous().numpy()],
                         wrist_image=[s["wrist_images"][0].permute(1,2,0).contiguous().numpy()],
                         state=s["state"].numpy(),lang=row["lang"],embodiment_id=25,action_hz=10.)
            result.append((idx,k,example,data[5][k:k+H].copy(),s["bounds"].numpy(),int(data[6][k])))
    return result


def probe(replica,step):
    records=[]
    for i,k,x,y,t,phase in examples():
        torch.manual_seed(12345+i*1000+k)
        out=predict(replica,x,stats)
        diff=out["actions"][:5]-y[:5]
        te=out["rotation_tolerance"][:5]-t[:5]
        records.append(dict(i=i,k=k,source=rows[i]["source"],task=rows[i]["task"],phase=phase,
             first5_mm=float(np.linalg.norm(diff[:,:3],axis=-1).mean()*1000),
             first5_rot_deg=float(np.degrees(np.linalg.norm(diff[:,3:6],axis=-1)).mean()),
             first5_grip_acc=float(((out["actions"][:5,6]>0)==(y[:5,6]>0)).mean()),
             tol_deg=float(np.degrees(np.abs(te)).mean()),
             excess_deg=float(np.degrees(te.clip(min=0)).mean())))
    all_records=[x for group in all_objects(records) for x in group]
    assert len(all_records)==114
    scores={}
    if rank==0:
        save_json(work/"probes"/f"{step:05d}.json",all_records)
        for tag,s in [("fixed",None),("fixed_nom",0),("fixed_tol",1)]:
            group=[r for r in all_records if s is None or r["source"]==s]
            for k in ("first5_mm","first5_rot_deg","first5_grip_acc","tol_deg","excess_deg"):
                scores[tag+"/"+k]=float(np.mean([r[k] for r in group]))
        print("FIXED",step,scores,flush=True)
    return scores


@torch.no_grad()
def evaluate(net,replica,step,opt):
    from model import load_base
    py_state,np_state=random.getstate(),np.random.get_state()
    opt.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    with torch.random.fork_rng(devices=[rank]):
        replica=TaskTolPolicy(load_base(),ttc_enabled=True) if replica is None else replica.cuda()
        replica.requires_grad_(False).eval()
        dst=dict(replica.named_parameters())
        with FSDP.summon_full_params(net,recurse=True,writeback=False):
            src={k.replace("_fsdp_wrapped_module.","").replace("_checkpoint_wrapped_module.",""):v
                 for k,v in net.named_parameters()}
            assert src.keys()==dst.keys(),(len(src),len(dst),list(dst.keys()-src.keys())[:3])
            for k,v in dst.items():
                assert v.shape==src[k].shape and v.dtype==src[k].dtype
                v.copy_(src[k])
            del src
        scores=probe(replica,step)
        replica.cpu()
    random.setstate(py_state)
    np.random.set_state(np_state)
    torch.cuda.empty_cache()
    if step in c["checkpoints"] or trial:
        save_checkpoint(step,replica,opt)
    return replica,scores

def identity(x):
    return x


def train():
    assert world==c["gpus"]==c["fsdp_devices"]==7 and c["accumulation"]==1
    b=c["batch_per_gpu"]
    assert b==12 and world*b==c["global_batch"]==84
    assert set(c["checkpoints"]) <= set(c["monitor"]["steps"])
    torch.manual_seed(c["seed"])
    random.seed(c["seed"])
    np.random.seed(c["seed"])
    loader=iter(DataLoader(PandaWindows(root,rank,world,b),batch_size=None,collate_fn=identity,
                           num_workers=c["workers"],prefetch_factor=2,multiprocessing_context="fork"))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=30))
    from model import load_base
    from starVLA.dataloader.latent_world_train_collator import LatentWorldTrainCollator
    from starVLA.model.framework.latent_world.processor_utils import build_latent_world_processor_spec
    from starVLA.model.framework.latent_world.runtime.freeze_policy import parse_policy_freeze_config, apply_policy_freeze
    model=load_base()
    a=model.policy_backend
    model.requires_grad_(True)
    apply_policy_freeze(a,parse_policy_freeze_config(c["freeze"]))
    model.train()
    spec=build_latent_world_processor_spec(policy_cfg=model.policy_cfg,vlm_model_id=model.config.framework.qwenvl.base_vlm)
    collate=LatentWorldTrainCollator(policy_cfg=model.policy_cfg,processor_spec=spec,act_queries=8,flow_queries=8,
                                    enable_primary_video_aug=False,enable_primary_random_resized_crop=False)
    assert not a.flow.config.use_state and not a.flow.config.token_independent_noise
    vlm=a.vlm.model
    assert not a.vlm.get_input_embeddings().weight.requires_grad and len(vlm.language_model.layers)==16
    def count(module):
        return sum(p.numel() for p in module.parameters() if p.requires_grad)
    groups={k:count(m) for k,m in [('vision',vlm.visual),('lm',vlm.language_model),('flow',a.flow),
                                      ('decoder',a.lam.decoder),('qformer',a.vlm_to_lam)]}
    assert min(groups.values())>0 and count(a.lam)==groups['decoder'] and count(model)==c["base_trainable_parameters"]
    if rank==0:
        save_json(work/"params.json",{k:[list(p.shape),str(p.dtype),p.requires_grad] for k,p in model.named_parameters()})
    assert c["tolerance_weight"]==1 and c["training_time_rtc"]
    assert math.isclose(a.model_cfg.perceptual_weight,.1) and math.isclose(a.model_cfg.lam_encoder_distill_weight,.1)
    policy=TaskTolPolicy(model,frozen=False,weight=c["tolerance_weight"],ttc_enabled=True)
    groups["tol"]=count(policy.dual)
    net=wrap(policy,rank,world).train()
    parts=[[p for p in module.parameters() if p.requires_grad] for module in (policy.base,policy.dual)]
    params=parts[0]+parts[1]
    assert len(set(params))==len(params)==len([p for p in net.parameters() if p.requires_grad])
    options=dict(c["adamw"])
    options["betas"]=tuple(options["betas"])
    opt=torch.optim.AdamW([{"params":ps} for ps in parts],lr=recipe.lr_at(c,1),**options)
    torch.manual_seed(c["seed"]+rank)
    save_json(work/f"rank{rank}.json",dict(pid=os.getpid(),ppid=os.getppid(),ticks=Path("/proc/self/stat").read_text().split()[21],
        rank=rank,world=world,groups=groups,optimizer=options,local_parameters=sum(p.numel() for p in params),
        sharding=str(net.sharding_strategy),torch=str(torch.__version__)))
    replica=None
    print("READY",rank,groups,flush=True)
    for step in range(1,(2 if trial else c["max_steps"])+1):
        then=time.monotonic()
        opt.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        samples=next(loader)
        assert sum(s["source"] for s in samples)==quota(step-1,rank,world,b)
        nt=quota(step-1,0,1,b*world)
        if step==1:
            first=all_objects([(s["source"],*s["window"]) for s in samples])
            assert len({tuple(t) for row in first for t in row})==84
            if rank==0:
                save_json(work/"first_batch.json",first)
        if trial and step==2:
            for s in samples:
                s["lang"]=max((r["lang"] for r in rows),key=len)
        batch=collate_batch(collate,samples,torch.stack([s.pop("bounds") for s in samples]),device)
        assert (batch["actions_mask"].sum((1,2))==56).all() and torch.isfinite(batch["actions"]).all()
        lr=recipe.set_step(opt,c,step)
        tlr=c["tolerance_lr"]*lr/c["lr"]
        opt.param_groups[1]["lr"]=tlr
        index=15000 if trial and step==2 else step-1
        a.set_flow_train_step(index)
        output=net(batch,training_step=index,total_training_steps=c["max_steps"])
        output["total_loss"].backward()
        names=list(output)
        losses=torch.stack([output[k].detach().float().reshape(()) for k in names])
        del output,batch,samples
        if step==1:
            missing=[k for k,p in net.named_parameters() if p.requires_grad and p.numel() and p.grad is None]
            assert not missing,missing[:8]
        grads=[[p.grad.detach() for p in ps if p.grad is not None and p.numel()] for ps in parts]
        sq=torch.stack([torch.stack([torch.linalg.vector_norm(g,dtype=torch.float32) for g in gs]).square().sum()
                        if gs else torch.zeros((),device=device) for gs in grads])
        dist.all_reduce(sq)
        norm=sq.sum().sqrt()
        assert torch.isfinite(norm) and torch.isfinite(losses).all()
        if step==1:
            assert (sq>0).all()
        factor=(c["gradient_clipping"]/(norm+1e-6)).clamp(max=1.)
        for gs in grads:
            for g in gs:
                g.mul_(factor)
        del g,gs,grads
        opt.step()
        dist.all_reduce(losses)
        rec=dict(zip(names,(losses/world).tolist()))
        rec.update(step=step,lr=lr,tolerance_lr=tlr,grad_norm=float(norm),tol_grad_norm=float(sq[1].sqrt()),
                   tolerance_samples=nt,nominal_samples=84-nt,samples=step*84)
        if trial and step==2:
            assert rec["ttc/delay_mean"]>0
        if (trial and step==2) or (not trial and step in c["monitor"]["steps"]):
            if rank==0:
                print("UPDATE",rec,flush=True)
            replica,scores=evaluate(net,replica,step,opt)
            rec.update(scores)
        peak=torch.tensor([torch.cuda.max_memory_allocated()//2**20,torch.cuda.memory_stats()["num_alloc_retries"],
                           torch.cuda.max_memory_reserved()//2**20],device=device)
        dist.all_reduce(peak,op=dist.ReduceOp.MAX)
        rec.update(peak_mib=int(peak[0]),retries=int(peak[1]),reserved_mib=int(peak[2]),seconds=time.monotonic()-then)
        if rank==0:
            with (work/"metrics.jsonl").open("a") as fp:
                print(json.dumps(rec,allow_nan=False),file=fp)
            if step<=5 or step%50==0:
                print("STEP",rec,flush=True)
    dist.barrier()
    dist.destroy_process_group()

if __name__=="__main__":
    train()
