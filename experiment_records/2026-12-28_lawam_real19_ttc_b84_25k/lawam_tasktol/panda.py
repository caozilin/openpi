"""Panda 1221 input adapter, paired with the verified Action7 sampling code."""

import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import IterableDataset
from torch.utils.data import get_worker_info

from .dual_flow import ORDER
from .dual_flow import H
from .dual_flow import normalize_bounds

REFERENCE = Path(
    os.getenv(
        "ACTION7_ROOT", Path(__file__).resolve().parents[2] / "experiment_records/2026-12-24_panda_lawam_full_b84_25k"
    )
).resolve()


def reference(name):
    """Load a named component from the pinned recipe, including its sibling imports."""
    import importlib

    sys.path.insert(0, str(REFERENCE))
    try:
        module = importlib.import_module(name)
    finally:
        sys.path.pop(0)
    if Path(module.__file__).resolve().parent != REFERENCE:
        raise ImportError(f"{name} shadowed the Action7 recipe, start a clean interpreter")
    return module


def read(name):
    return json.loads((REFERENCE / name).read_text())


@lru_cache(maxsize=32)
def labels(data_root, relative):
    ds = reference("franka_mujoco_dataset")
    if tuple(ds.ROTATION_TOLERANCE_ORDER) != ORDER:
        raise ValueError("Unexpected tolerance axis order")
    path = Path(data_root) / relative
    doc, digest = ds.read_trajectory(path)
    limits = ds.load_rotation_tolerance(
        path, doc, digest, coordinate_convention=ds.PHASE_DEPENDENT_TOLERANCE_CONVENTION
    )
    rad = torch.from_numpy(limits)
    normalize_bounds(rad)  # Validate here, keep radian units until the flow loss.
    return rad


class Windows(IterableDataset):
    """Original 67:33 window stream, independent labels from each actual observation."""

    def __init__(self, rank, world, batch):
        super().__init__()
        self.rank, self.world, self.batch = rank, world, batch

    def __iter__(self):
        sampler = reference("sampler")
        data_root = reference("panda_data").ROOT
        if data_root.resolve() != Path(os.environ["DATA"]).resolve():
            raise ValueError("DATA changed after loading panda_data")
        info = get_worker_info()
        worker, workers = (info.id, info.num_workers) if info else (0, 1)
        for samples in sampler.batches(
            read("episodes.json"), read("stats.json"), self.rank, self.world, self.batch, worker, workers
        ):
            windows = []
            for sample in samples:
                relative, start = sample["window"]
                target = labels(data_root, relative)[start : start + H]
                if target.shape != (H, 6) or sample["action"].shape != (H, 7):
                    raise ValueError(f"Truncated window: {relative} at {start}")
                windows.append(target)
            yield samples, torch.stack(windows)


def collate_batch(collator, samples, tolerance, device):
    batch = collator(samples)
    reference("action7_lora").check_action7_batch(batch)
    if not torch.equal(batch["actions"][:, :H, :7], torch.stack([s["action"] for s in samples])):
        raise ValueError("Collator changed sample order or action values")
    batch["rotation_tolerance"] = tolerance
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def check_data(root):
    count = np.zeros((2, 3), dtype=np.int64)
    for row in read("episodes.json"):
        tol = labels(root, row["path"])
        if tol.shape != (row["frames"], 6):
            raise ValueError(row["path"])
        count[row["source"]] += (1, len(tol), int((tol > 0).any(-1).sum()))
    print("episodes, frames, frames with a nonzero bound, nominal then tolerance:", count.tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    check_data(parser.parse_args().root)
