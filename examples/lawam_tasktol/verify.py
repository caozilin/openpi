"""One-window parity gate for the actual LaWAM model, with or without a trained T head."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from .dual_flow import LIMIT
from .dual_flow import H
from .panda import labels
from .panda import read
from .panda import reference
from .policy import build_model
from .policy import load_policy


@torch.inference_mode()
def check(policy, example, seed):
    """Use the identical A weights in both calls, including for a joint checkpoint."""
    policy.eval()
    torch.manual_seed(seed)
    ref = policy.base.predict_action([example])["normalized_actions"]
    if ref.shape != (1, H, 32):
        raise ValueError("Unexpected original action shape")
    torch.manual_seed(seed)
    out = policy.predict_action([example])
    torch.manual_seed(seed)
    alt = policy.predict_action([example], tolerance_noise=torch.full((1, H, 6), 4.0))
    a, t = out["normalized_actions"], out["rotation_tolerance"]
    if a.shape != (1, H, 7) or t.shape != (1, H, 6):
        raise ValueError("Expected two output streams")
    if not all(np.isfinite(x).all() for x in (a, ref, t, *alt.values())) or t.min() < 0 or t.max() > LIMIT + 1e-6:
        raise ValueError("Invalid outputs")
    ref = ref[..., :7]
    # A different attention sequence length can select a different CUDA kernel.
    np.testing.assert_allclose(a, ref, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(alt["normalized_actions"], a, atol=1e-6, rtol=0)
    return {
        "seed": seed,
        "max_abs_action_vs_original": float(np.max(np.abs(a - ref))),
        "max_abs_action_when_t_noise_changed": float(np.max(np.abs(a - alt["normalized_actions"]))),
        "max_abs_t_change_rad": float(np.max(np.abs(t - alt["rotation_tolerance"]))),
    }, t[0]


def window(index, start):
    data = reference("panda_data")
    rows = read("episodes.json")
    if not 0 <= index < len(rows) or not 0 <= start <= rows[index]["frames"] - H:
        raise ValueError("Choose a complete H8 window")
    row = rows[index]
    main, wrist, _, state = data.episode(row, read("stats.json"))

    def image(frames):
        return frames[start].permute(1, 2, 0).contiguous().numpy()

    example = {
        "primary_image": [image(main)],
        "wrist_image": [image(wrist)],
        "state": state[start : start + 1].numpy(),
        "lang": row["lang"],
        "embodiment_id": 25,
        "action_hz": 10.0,
    }
    return example, labels(data.ROOT, row["path"])[start : start + H].numpy(), row["path"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action7", type=Path, help="Required unless checking a joint checkpoint")
    parser.add_argument("--checkpoint", type=Path, help="Optional step directory, otherwise use a random T head")
    parser.add_argument("--index", type=int, default=0, help="Zero-based episodes.json row")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if not args.action7 and not args.checkpoint:
        parser.error("Pass --action7 or a joint --checkpoint")
    if not torch.cuda.is_available() or not os.getenv("DATA") or not os.getenv("CKPT"):
        parser.error("CUDA, DATA and CKPT are required")
    torch.manual_seed(args.seed)
    example, target, path = window(args.index, args.start)
    policy = load_policy(args.checkpoint, action7=args.action7) if args.checkpoint else build_model(args.action7)
    report, t = check(policy, example, args.seed)
    report.update(
        path=path, start=args.start, checkpoint=str(args.checkpoint) if args.checkpoint else "random T, parity only"
    )
    if args.checkpoint:
        report["one_window_t_mae_rad"] = float(np.abs(t - target).mean())
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
