"""Single-node torchrun entry point for Panda 1221. Never writes to the parent run."""

import argparse
import contextlib
import json
import math
import os
from pathlib import Path
import random

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP  # noqa: N817
from torch.distributed.fsdp.wrap import ModuleWrapPolicy
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from . import ttc
from .dual_flow import LIMIT
from .dual_flow import ORDER
from .dual_flow import H
from .panda import Windows
from .panda import collate_batch
from .panda import read
from .policy import FORMAT
from .policy import build_model
from .policy import sha256


def wrap(policy, rank, world):
    if world == 1:
        return policy
    if policy.frozen:
        # The base is frozen and identical on all ranks. Avoid DDP broadcasts of its buffers.
        return DistributedDataParallel(policy, device_ids=[rank], broadcast_buffers=False)
    b = policy.base.policy_backend
    vlm = b.vlm.model
    layers = {
        type(m)
        for m in (
            vlm,
            vlm.language_model.layers[0],
            vlm.visual.blocks[0],
            b.flow.DiT.transformer_blocks[0],
            b.lam.decoder.dec_layers[0],
        )
    }
    return FSDP(
        policy,
        device_id=rank,
        use_orig_params=True,
        auto_wrap_policy=ModuleWrapPolicy(layers),
        ignored_states=[p for p in policy.parameters() if not p.requires_grad],
        limit_all_gathers=True,
    )


def save(net, policy, output, step, parent_hash, rank, world, *, total_steps=None):
    ctx = (
        FSDP.summon_full_params(net, writeback=False, rank0_only=True, offload_to_cpu=True)
        if isinstance(net, FSDP)
        else contextlib.nullcontext()
    )
    with ctx:
        if rank == 0:
            folder = output / f"step_{step:05d}.partial"
            folder.mkdir()

            def cpu_copy(items):
                values = {k: v.detach().cpu() for k, v in items}
                if not all(torch.isfinite(v).all() for v in values.values()):
                    raise FloatingPointError("Refusing to publish nonfinite weights")
                return values

            if not policy.frozen:
                torch.save(
                    cpu_copy((k.replace("_fsdp_wrapped_module.", ""), v) for k, v in policy.base.named_parameters()),
                    folder / "action7.pt",
                )
            torch.save(
                {
                    "format": FORMAT,
                    "order": ORDER,
                    "limit": LIMIT,
                    "horizon": H,
                    "step": step,
                    "frozen": policy.frozen,
                    "ttc": ttc.protocol()
                    if policy.ttc_enabled and ttc.schedule(step - 1, total_steps)[0] > 0
                    else None,
                    "parent_sha256": parent_hash,
                    "dual": cpu_copy(policy.dual.state_dict().items()),
                },
                folder / "tolerance.pt",
            )
            (folder / "files.sha256").write_text(
                "".join(f"{sha256(p)}  {p.name}\n" for p in sorted(folder.glob("*.pt")))
            )
            folder.rename(folder.with_suffix(""))
    if world > 1:
        dist.barrier()


def train(args, rank, world):
    device = torch.device("cuda", rank)
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
        parent_hash = sha256(args.action7)
        meta = dict(
            vars(args),
            parent_sha256=parent_hash,
            world=world,
            global_batch=world * args.batch,
            data=os.environ["DATA"],
            stats=read("stats.json"),
            order=ORDER,
            limit_rad=LIMIT,
            ttc_schedule=({"target": ttc.TARGET, "warmup": ttc.WARMUP, "ramp_end": ttc.RAMP_END} if args.ttc else None),
        )
    else:
        parent_hash = None
    if world > 1:
        dist.barrier()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    from starVLA.dataloader.latent_world_train_collator import LatentWorldTrainCollator
    from starVLA.model.framework.latent_world.processor_utils import build_latent_world_processor_spec

    policy = build_model(args.action7, frozen=args.scope == "tolerance", weight=args.tol_weight, ttc_enabled=args.ttc)
    base = policy.base
    spec = build_latent_world_processor_spec(
        policy_cfg=base.policy_cfg, vlm_model_id=base.config.framework.qwenvl.base_vlm
    )
    collator = LatentWorldTrainCollator(
        policy_cfg=base.policy_cfg,
        processor_spec=spec,
        act_queries=8,
        flow_queries=8,
        enable_primary_video_aug=False,
        enable_primary_random_resized_crop=False,
    )
    if rank == 0:
        meta.update(tolerance_parameters=sum(p.numel() for p in policy.dual.parameters()))
        (args.output / "config.json").write_text(json.dumps(meta, default=str, indent=2))
    net = wrap(policy, rank, world).train()
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-8, foreach=False)
    torch.manual_seed(args.seed + rank)
    windows = Windows(rank, world, args.batch)
    batches = iter(
        DataLoader(
            windows,
            batch_size=None,
            num_workers=args.workers,
            multiprocessing_context="spawn" if args.workers else None,
        )
    )
    warmup = max(1, int(args.steps * 0.05))
    for step in range(1, args.steps + 1):
        samples, targets = next(batches)
        batch = collate_batch(collator, samples, targets, device)
        opt.zero_grad(set_to_none=True)
        scale = (
            step / warmup
            if step <= warmup
            else 0.5 + 0.5 * math.cos(math.pi * (step - warmup) / max(1, args.steps + 1 - warmup))
        )
        opt.param_groups[0]["lr"] = args.lr * scale
        policy.base.policy_backend.set_flow_train_step(step - 1)
        losses = net(batch, training_step=step - 1, total_training_steps=args.steps)
        losses["total_loss"].backward()
        norm = net.clip_grad_norm_(1.0) if isinstance(net, FSDP) else torch.nn.utils.clip_grad_norm_(params, 1.0)
        metrics = torch.stack([v.detach().float() for v in losses.values()] + [norm.float()])
        if world > 1:
            dist.all_reduce(metrics)
            metrics /= world
        if not metrics.isfinite().all():
            raise FloatingPointError(f"Nonfinite loss/gradient at {step}")
        opt.step()
        if rank == 0:
            record = dict(zip([*losses, "grad_norm"], metrics.tolist(), strict=True), step=step, lr=args.lr * scale)
            with (args.output / "metrics.jsonl").open("a") as f:
                print(json.dumps(record, allow_nan=False), file=f)
            if step <= 3 or step % 25 == 0:
                print(record, flush=True)
        if step % args.save_every == 0 or step == args.steps:
            save(net, policy, args.output, step, parent_hash, rank, world, total_steps=args.steps)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--action7", type=Path, required=True, help="Panda 25k pytorch_model.pt")
    p.add_argument("--output", type=Path, required=True, help="New run directory")
    p.add_argument("--scope", choices=["tolerance", "joint"], default="tolerance")
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--batch", type=int, default=2, help="Per GPU")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--tol-weight", type=float, default=1.0)
    p.add_argument("--ttc", action="store_true", help="Train both token streams with pi05 TTC delays (0-3 steps)")
    p.add_argument("--seed", type=int, default=2026)
    a = p.parse_args()
    if min(a.steps, a.batch, a.save_every) < 1 or a.workers < 0 or not 0 < a.lr < 1:
        p.error("Invalid schedule")
    if not torch.cuda.is_available() or not os.getenv("DATA") or not os.getenv("CKPT"):
        p.error("CUDA, DATA and CKPT are required")
    rank = int(os.getenv("LOCAL_RANK", "0"))
    world = int(os.getenv("WORLD_SIZE", "1"))
    if world != int(os.getenv("LOCAL_WORLD_SIZE", "1")) or rank != int(os.getenv("RANK", "0")):
        p.error("Use one node")
    torch.cuda.set_device(rank)
    if world > 1:
        dist.init_process_group("nccl")
    try:
        train(a, rank, world)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
