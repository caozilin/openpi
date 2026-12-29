"""Full H8 windows of the audited 1221 Panda mixed-observation dataset."""
import json
import os
from pathlib import Path

import av
import cv2
import numpy as np
import torch

import franka_mujoco_dataset as dataset

ROOT = Path(os.environ.get("DATA", "/mnt/SharedData/czl/raw/panda_16x50_mix20_phase_end_fps_20261221"))
RUN = Path(__file__).resolve().parent
H = 8


def quota(step, rank, world, batch):
    """Zero-based step. Round cumulative global quota and rotate residuals across ranks."""
    def cumulative(i):
        return (i * world * batch * 33 + 50) // 100
    return ((cumulative(step + 1) + rank) // world - (cumulative(step) + rank) // world)


def read_episode(path):
    doc, _ = dataset.read_trajectory(path)
    frames = doc["trajectory"]
    action = np.array([x["action"] for x in frames], np.float32)
    state = np.array([list(x["ee_state"]["position_m"]) + list(x["ee_state"]["rotation_vector_base_rad"]) +
                      [np.mean(x["gripper_state"]["finger_positions_m"])] for x in frames], np.float32)
    assert state.shape == (len(frames), 7) and np.isfinite(state).all()
    return doc["episode"], action, state


def prepare():
    tasks = json.loads((ROOT/"dataset_manifest.json").read_text())["tasks"]
    rows, values, keys = [], [], set()
    for path in sorted(ROOT.glob("*/panda/*/*/episode_*/trajectory.json")):
        relative = path.parent.relative_to(ROOT)
        src = int(relative.parts[0] == "tolerance")
        task, seed = relative.parts[-2], int(relative.name.split("_seed_")[1])
        if (seed in tasks[task]["selected_seeds"]) != bool(src):
            continue
        meta, x, _ = read_episode(path.parent)
        assert (task, seed) not in keys and meta["seed"] == seed and len(x) >= H
        keys.add((task, seed))
        rows.append(dict(path=str(relative), source=src, frames=len(x), lang=meta["instruction"]))
        values.append(x)
    assert keys == {(t,s) for t in tasks for s in range(50)}
    assert [sum(r["frames"] for r in rows if r["source"] == i) for i in range(2)] == [114288,27944]
    assert sum(r["source"] for r in rows) == 160 and len(rows) == 800
    x = np.concatenate(values)
    lo, hi = np.quantile(x, [.01, .99], axis=0)
    assert (hi > lo).all() and lo[6] == -1 and hi[6] == 1
    stats = dict(q01=lo.tolist(), q99=hi.tolist(), 
                 units="m,rad,gripper", fps=10, horizon=H, gripper_unscaled=True)
    for name, data in [('stats',stats), ('episodes',rows)]:
        (RUN/f"{name}.json").write_text(json.dumps(data, indent=2))
    print("DATA", len(rows), len(x), len({r["lang"] for r in rows}), stats)


def video(path, n):
    with av.open(str(path)) as v:
        v.streams.video[0].thread_count = 1
        frames = [cv2.resize(f.to_ndarray(format="rgb24"), (256,256), interpolation=cv2.INTER_LINEAR)
                  for f in v.decode(video=0)]
    assert len(frames) == n, path
    return torch.from_numpy(np.stack(frames)).permute(0,3,1,2).contiguous()


def episode(row, stats):
    path = ROOT / row["path"]
    meta, x, state = read_episode(path)
    n = row["frames"]
    assert meta["instruction"] == row["lang"] and len(x) == n
    lo, hi = [np.asarray(stats[k], np.float32) for k in ("q01", "q99")]
    assert x.shape == (n,7) and lo.shape == hi.shape == (7,)
    y = np.clip(2 * (x-lo)/(hi-lo)-1, -1, 1)
    y[:,6] = x[:,6]
    main, wrist = (video(path / (name+"_rgb.mp4"), n) for name in ("main","wrist"))
    return main, wrist, torch.from_numpy(y), torch.from_numpy(state)


def sample(row, data, k):
    main, wrist, y, state = data
    return dict(primary_videos=torch.stack([main[k],main[min(k+H,len(y)-1)]])[None],
                wrist_images=wrist[k:k+1].clone(), state=state[k:k+1].clone(),
                action=y[k:k+H].clone(), lang=row["lang"], embodiment_id=25, action_hz=10.,
                source=row["source"], window=(row["path"],k))


if __name__ == "__main__":
    prepare()
