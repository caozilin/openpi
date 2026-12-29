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
from action7_lora import check_action7_batch
from action_diagnostics import training_forward, reduce_parts, probe
from sampler import PandaWindows, quota
from common import checkpoint, read, T
resume=int(os.environ['RESUME_STEP'])
stop=int(os.environ['STOP_STEP'])
assert [resume,stop] in [list(pair) for pair in zip(recipe.load()['checkpoints'],recipe.load()['checkpoints'][1:])]
segment=Path(os.environ['SEGMENT'])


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


def save_checkpoint(step, replica, optimizer):
    # All ranks use identical sharding and original parameter order for optimizer restore.
    folder = root/"outputs"/f"step_{step:05d}.partial"
    if rank == 0:
        folder.mkdir()
    dist.barrier()
    paths = [folder/f"rank{rank}.pt"]
    state = optimizer.state_dict()
    state["state"] = {idx: dict(entry) for idx, entry in state["state"].items()}
    for entries in state["state"].values():
        for key, v in list(entries.items()):
            if torch.is_tensor(v):
                entries[key] = v.detach().cpu().clone()
    torch.save(dict(step=step, rank=rank, world=world, optimizer=state, cpu_rng=torch.get_rng_state(),
                    gpu_rng=torch.cuda.get_rng_state(), python_rng=random.getstate()), paths[0])
    del state
    if rank == 0:
        weights = dict(replica.named_parameters())
        assert len(weights) == 1419
        paths.append(folder/"pytorch_model.pt")
        torch.save({k:v.detach() for k,v in weights.items()}, paths[1])
        save_json(folder/"metadata.json", dict(step=step, config=c, statistics=json.loads((root/"stats.json").read_text()),
                  request_sha256=digest(root/"request.sha256"), workers=2))
        paths.append(folder/"metadata.json")
    for path in paths:
        if path.suffix == ".pt":
            loaded = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
            if "optimizer" in loaded:
                assert loaded["step"] == step and loaded["rank"] == rank
                assert len(loaded["optimizer"]["state"]) == len(optimizer.state)
                for entry in loaded["optimizer"]["state"].values():
                    assert int(entry["step"]) == step
                    assert all(torch.isfinite(v).all() for v in entry.values() if torch.is_tensor(v))
            else:
                assert loaded.keys() == weights.keys()
                for k,v in loaded.items():
                    assert torch.isfinite(v).all() and torch.equal(v,weights[k])
            del loaded
    reports = all_objects({p.name:digest(p) for p in paths})
    if rank == 0:
        hashes = {k:v for report in reports for k,v in report.items()}
        assert len(hashes)==world+2
        (folder/"files.sha256").write_text("".join(f"{v}  {k}\n" for k,v in sorted(hashes.items())))
        target = folder.with_suffix("")
        folder.rename(target)
        with (root/"outputs.sha256").open("a") as fp:
            print(digest(target/"files.sha256"), " outputs/"+target.name+"/files.sha256", file=fp)
        print("CHECKPOINT",step,flush=True)
    dist.barrier()


@torch.no_grad()
def evaluate(net, replica, collate, step, optimizer):
    # No forward under summon_full_params. Ranks run different numbers of fixed episodes.
    from model import load_base
    py_state, np_state = random.getstate(), np.random.get_state()
    optimizer.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    with torch.random.fork_rng(devices=[rank]):
        replica = load_base() if replica is None else replica.cuda()
        replica.requires_grad_(False).eval()
        dst = dict(replica.named_parameters())
        with FSDP.summon_full_params(net, recurse=True, writeback=False):
            src = {k.replace("_fsdp_wrapped_module.",""):p for k,p in net.named_parameters()}
            assert src.keys() == dst.keys() and len(src) == 1419, (len(src),len(dst),list(dst.keys()-src.keys())[:3])
            for key, p in dst.items():
                assert p.shape == src[key].shape and p.dtype == src[key].dtype
                p.copy_(src[key])
            del src
        scores = probe(replica,collate,rank,step)
        replica.cpu()
        if step in c["checkpoints"]:
            save_checkpoint(step, replica, optimizer)
    random.setstate(py_state)
    np.random.set_state(np_state)
    torch.cuda.empty_cache()
    return replica, scores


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
    loader=iter(DataLoader(PandaWindows(root,rank,world,b,resume),batch_size=None,collate_fn=identity,
                           num_workers=2,prefetch_factor=2,multiprocessing_context="fork"))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=30))
    from model import load_base
    from starVLA.dataloader.latent_world_train_collator import LatentWorldTrainCollator
    from starVLA.model.framework.latent_world.processor_utils import build_latent_world_processor_spec
    from starVLA.model.framework.latent_world.runtime.freeze_policy import parse_policy_freeze_config, apply_policy_freeze
    model=load_base()
    source=checkpoint(resume)
    weights=torch.load(source/'pytorch_model.pt',map_location="cpu",weights_only=True,mmap=True)
    original=dict(model.named_parameters())
    assert original.keys()==weights.keys() and len(weights)==1419
    with torch.no_grad():
        for k,p in original.items():
            assert p.dtype==weights[k].dtype and p.shape==weights[k].shape
            p.copy_(weights[k])
    del weights,original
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
    assert min(groups.values())>0 and count(a.lam)==groups['decoder'] and count(model)==c['trainable_parameters']
    if rank==0:
        save_json(segment/"params.json",{k:[list(p.shape),str(p.dtype),p.requires_grad] for k,p in model.named_parameters()})
    cls={type(m) for m in [vlm,vlm.language_model.layers[0],vlm.visual.blocks[0],
                           a.flow.DiT.transformer_blocks[0],a.lam.decoder.dec_layers[0]]}
    net=FSDP(model,device_id=rank,use_orig_params=True,auto_wrap_policy=ModuleWrapPolicy(cls),
             ignored_states=[p for p in model.parameters() if not p.requires_grad],
             sharding_strategy=ShardingStrategy.FULL_SHARD,limit_all_gathers=True)
    params=[p for p in net.parameters() if p.requires_grad]
    opt=recipe.make_optimizer(params,c)
    assert sum(p.numel() for p in params)==read(T/f'rank{rank}.json')['local_parameters']
    state=torch.load(source/f"rank{rank}.pt",map_location='cpu',weights_only=True,mmap=True)
    assert (state["step"],state["rank"],state["world"])==(resume,rank,world)
    opt.load_state_dict(state["optimizer"])
    assert math.isclose(opt.param_groups[0]["lr"],recipe.lr_at(c,resume))
    assert len(opt.state)>0
    for parameter,parts in opt.state.items():
        assert int(parts['step'])==resume
        for key in ['exp_avg','exp_avg_sq']:
            assert parts[key].shape==parameter.shape and parts[key].device==parameter.device
    torch.set_rng_state(state['cpu_rng'])
    torch.cuda.set_rng_state(state['gpu_rng'],rank)
    random.setstate(state['python_rng'])
    del state
    print("RESTORED",resume,rank,len(opt.state),flush=True)
    save_json(segment/f"rank{rank}.json",dict(pid=os.getpid(),ppid=os.getppid(),ticks=Path("/proc/self/stat").read_text().split()[21],
        rank=rank,world=world,groups=groups,optimizer={k:v for k,v in opt.param_groups[0].items() if k!="params"},
        local_parameters=sum(p.numel() for p in params),sharding=str(net.sharding_strategy),torch=str(torch.__version__)))
    replica=None
    names=["total_loss","loss_flow","loss_perceptual","loss_distill"]
    start=time.monotonic()
    for step in range(resume+1,stop+1):
        then=time.monotonic()
        opt.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        samples=next(loader)
        assert sum(s["source"] for s in samples)==quota(step-1,rank,world,b)
        nt=quota(step-1,0,1,b*world)
        batch=collate(samples)
        check_action7_batch(batch)
        assert (batch["actions_mask"].sum((1,2))==56).all() and torch.isfinite(batch["actions"]).all()
        if step==resume+1:
            assert torch.equal(batch["actions"][:,:8,:7],torch.stack([s["action"] for s in samples]))
            first=all_objects([(s["source"], *s["window"]) for s in samples])
            assert len({tuple(t) for row in first for t in row})==84
            if rank==0:
                assert json.loads(json.dumps(first))==read(root/"windows.json")[str(resume)]
                save_json(segment/"first_batch.json",first)
        batch={k:v.cuda() if torch.is_tensor(v) else v for k,v in batch.items()}
        lr=recipe.set_step(opt,c,step)
        output,parts=training_forward(net,batch,samples)
        output["total_loss"].backward()
        losses=torch.stack([output[k].detach().float() for k in names])
        del output,batch,samples
        if step==resume+1:
            assert not [k for k,p in net.named_parameters() if p.requires_grad and p.numel() and p.grad is None]
        grads=[p.grad.detach() for p in params if p.grad is not None and p.numel()]
        sq=torch.stack([torch.linalg.vector_norm(g,dtype=torch.float32) for g in grads]).square().sum()
        dist.all_reduce(sq)
        norm=sq.sqrt()
        assert torch.isfinite(norm) and torch.isfinite(losses).all()
        factor=(c["gradient_clipping"]/(norm+1e-6)).clamp(max=1.)
        for g in grads:
            g.mul_(factor)
        del g,grads
        opt.step()
        dist.all_reduce(losses)
        values=(losses/world).tolist()
        details=reduce_parts(parts,b*world,values[1])
        peak=torch.tensor([torch.cuda.max_memory_allocated()//2**20,torch.cuda.memory_stats()["num_alloc_retries"]],device=device)
        dist.all_reduce(peak,op=dist.ReduceOp.MAX)
        rec=dict(zip(names,values))
        rec.update(details)
        rec.update(step=step,lr=lr,grad_norm=float(norm),nominal=84-nt,tolerance=nt,peak_MiB=int(peak[0]),
                   alloc_retries=int(peak[1]),update_seconds=time.monotonic()-then)
        if step in c["monitor"]["steps"]:
            if rank==0:
                print("PROBE START",step,rec,flush=True)
            tick=time.monotonic()
            replica,scores=evaluate(net,replica,collate,step,opt)
            rec.update(scores)
            rec["fixed/seconds"]=time.monotonic()-tick
        if rank==0:
            rec["seconds_per_step"]=(time.monotonic()-start)/(step-resume)
            with (root/"metrics.jsonl").open("a") as fp:
                print(json.dumps(rec,allow_nan=False),file=fp)
            if step<=resume+5 or step%50==0:
                print("STEP",step,rec,flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__=="__main__":
    train()
