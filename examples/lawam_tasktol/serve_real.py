"""Serve a Panda LaWAM Action7 or dual-token checkpoint with physical OpenPI actions."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

from examples.franka import real_server as wire
from examples.franka.release_hashes import lawam_files


def prepare(obs):
    main, wrist = (cv2.resize(im, (256, 256), interpolation=cv2.INTER_LINEAR) for im in wire.images(obs, (224, 224)))
    state = wire.array(obs["observation/state"], (7,))
    if not 0 <= state[6] <= 0.040001:
        raise ValueError("Expected measured finger half width in metres")
    return {
        "primary_image": [main],
        "wrist_image": [wrist],
        "lang": obs["prompt"],
        "state": state.astype(np.float32)[None],
        "embodiment_id": 25,
        "action_hz": 10.0,
    }


class LaWAMPolicy:
    def __init__(self, model, stats, *, dual, release, checkpoint_id):
        self.model = model
        self.dual = dual
        self.lo, self.hi = (wire.array(stats[key], (7,)).astype(np.float32) for key in ("q01", "q99"))
        if not np.all(self.hi > self.lo) or not np.isfinite([self.lo, self.hi]).all():
            raise ValueError("Bad Action7 quantiles")
        self.stats = {"q01": self.lo, "q99": self.hi}
        self.metadata = {
            "franka": wire.contract("lawam", tolerance=dual),
            "release": release,
            "checkpoint_id": checkpoint_id,
        }
        if dual:
            self.metadata.update(model.get_server_metadata())

    def infer(self, obs):
        example = prepare(obs)
        if "_ttc" in obs:
            if "ttc" not in self.metadata:
                raise ValueError("Checkpoint does not support TTC")
            example["_ttc"] = obs["_ttc"]
        if self.dual:
            from .policy import predict

            return predict(self.model, example, stats=self.stats)
        prediction = self.model.predict_action([example])["normalized_actions"]
        raw = wire.array(prediction, (1, 8, 7) if np.shape(prediction) == (1, 8, 7) else (1, 8, 32))
        x = raw[0, :, :7].astype(np.float32)
        actions = self.lo + (np.clip(x, -1, 1) + 1) * 0.5 * (self.hi - self.lo)
        actions[:, 6] = x[:, 6]
        if not np.isfinite(actions).all():
            raise ValueError("Invalid Action7 output")
        return {"actions": actions}

    def reset(self):
        # No server-side prefix. Each request carries its own TTC blocks.
        pass


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dual", type=Path, help="Dual-token checkpoint directory")
    p.add_argument("--action7", type=Path, help="Standalone weights or parent of a frozen tolerance head")
    p.add_argument("--stats", required=True, type=Path, help="Training Action7 q01/q99 JSON")
    p.add_argument("--release", type=Path, help="Real training manifest. Omit for offline-only serving")
    p.add_argument("--port", type=int, default=8001)
    args = p.parse_args()
    if not (args.dual or args.action7):
        p.error("Specify --dual or --action7")
    from . import policy

    if not os.getenv("CKPT"):
        p.error("Set CKPT to the LaWAM base checkpoint")
    hashes = lawam_files(Path(os.environ["CKPT"]).absolute(), args.stats, args.action7, args.dual)
    stats = json.loads(args.stats.read_text())
    release = "offline"
    if args.release:
        receipt = json.loads(args.release.read_text())
        if (
            receipt.get("sha256") != hashes
            or receipt.get("observation") != "real224_rgb_state7"
            or receipt.get("domain") != "franka_real"
            or not receipt.get("dataset_id")
        ):
            p.error("Real release does not match weights, stats or observation profile")
        release = "franka_real"
    if args.dual:
        model = policy.load_policy(args.dual, action7=args.action7)
    else:
        model = policy.reference("model").load_base()
        policy.restore_parameters(model, args.action7)
        model.eval().requires_grad_(requires_grad=False)
    adapter = LaWAMPolicy(model, stats, dual=bool(args.dual), release=release, checkpoint_id=hashes)
    if args.release:
        adapter.metadata["dataset_id"] = receipt["dataset_id"]
    wire.run(adapter, args.port)


if __name__ == "__main__":
    main()
