"""PyTorch counterpart of openpi.models.rtc for LaWAM's clean-at-one flow."""

from typing import NamedTuple

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional

H = 8
TARGET = (0.10, 0.05, 0.80, 0.05)
WARMUP = 0.2
RAMP_END = 0.6
BLOCKS = {"actions": 7, "rotation_tolerance": 6}


def schedule(step, total):
    if type(step) is not int or type(total) is not int or not 0 <= step < total:
        raise ValueError("TTC needs a zero-based training step and a positive training budget")
    alpha = min(1.0, max(0.0, (step / total - WARMUP) / (RAMP_END - WARMUP)))
    probs = tuple(alpha * p + ((1 - alpha) if i == 0 else 0) for i, p in enumerate(TARGET))
    return alpha, probs


def training_delays(step, total, target):
    alpha, probs = schedule(step, total)
    delays = torch.zeros(len(target), dtype=torch.long, device=target.device)
    if alpha > 0:
        delays = torch.multinomial(torch.tensor(probs, device=target.device), len(target), replacement=True)
    metrics = {
        "ttc/alpha": delays.new_tensor(alpha, dtype=torch.float32),
        "ttc/delay_mean": delays.float().mean(),
        **{f"ttc/delay_{i}_fraction": (delays == i).float().mean() for i in range(len(TARGET))},
    }
    return (delays if alpha > 0 else None), metrics


def prefix_mask(lengths, batch, device):
    if lengths.shape != (batch,) or lengths.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected one integer TTC delay per window")
    if ((lengths < 0) | (lengths >= len(TARGET))).any():
        raise ValueError("TTC delay must be in 0..3")
    return torch.arange(H, device=device)[None] < lengths.to(device)[:, None]


def token_buckets(flow, bucket, known, future_count):
    # A and T use the same time. The learned future tokens use LaWAM's
    # native mean over the valid trajectory timestamps.
    times = torch.where(known, flow.config.num_timestep_buckets - 1, bucket[:, None])
    return flow._build_hidden_timesteps(  # noqa: SLF001
        action_timesteps=times.repeat(1, 2),
        token_valid=torch.ones_like(times, dtype=torch.bool).repeat(1, 2),
        has_state_token=False,
        future_token_count=future_count,
    )


def suffix_losses(action_error, tolerance_error, known):
    # DDP/FSDP average gradients across ranks. Normalize both streams by the
    # global number of valid steps, even if ranks sampled different delays.
    count = (~known).sum(dtype=torch.float32)
    if dist.is_initialized():
        dist.all_reduce(count)
        count /= dist.get_world_size()

    def loss(error):
        mse = error.float().square().mean(dim=-1)
        return mse.masked_fill(known, 0).sum() / count

    return loss(action_error), loss(tolerance_error)


class Prior(NamedTuple):
    actions: torch.Tensor
    tolerance: torch.Tensor
    lengths: torch.Tensor

    def clamp(self, known, a, t):
        return (
            torch.where(known[..., None], functional.pad(self.actions.to(a), (0, 25)), a),
            torch.where(known[..., None], self.tolerance.to(t), t),
        )


def protocol():
    return {
        "version": 1,
        "space": "model_normalized",
        "action_horizon": H,
        "max_delay": len(TARGET) - 1,
        "blocks": BLOCKS.copy(),
    }


def parse_request(request):
    if not isinstance(request, dict) or request.get("version") != 1 or request.get("space") != "model_normalized":
        raise ValueError("Expected a TTC v1 model_normalized request")
    delay, blocks = request.get("delay"), request.get("prefixes")
    if type(delay) is not int or not 0 <= delay < len(TARGET):
        raise ValueError("Invalid TTC delay")
    if not isinstance(blocks, dict):
        raise ValueError("Expected TTC prefixes")
    if not blocks and not delay:
        return None
    if set(blocks) != set(BLOCKS):
        raise ValueError("TTC requires both actions and rotation_tolerance")
    values = []
    for key, width in BLOCKS.items():
        x = np.asarray(blocks[key])
        if x.shape != (H, width) or not np.issubdtype(x.dtype, np.floating) or not np.isfinite(x).all():
            raise ValueError(f"Invalid TTC prefix for {key}")
        values.append(torch.tensor(x, dtype=torch.float32)[None])
    return Prior(*values, torch.tensor([delay])) if delay else None
