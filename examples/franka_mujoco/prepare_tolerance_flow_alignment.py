"""Build and verify the Panda 1204 tolerance-flow-alignment training dataset."""

import argparse
from collections import Counter
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pyarrow.parquet as pq

from openpi.shared import franka_mujoco_dataset as source_format
from openpi.shared import normalize

MEDIA_FILES = ("trajectory.json", "main_rgb.mp4", "wrist_rgb.mp4")


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stage_raw(selection, nominal_root, replay_root, target):
    plan = read(selection)["tasks"]
    assert len(plan) == 16
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
        stage = Path(temporary)
        frames = Counter()
        for task, spec in sorted(plan.items()):
            selected = set(spec["seeds"])
            assert len(selected) == 10
            assert {case["seed"] for case in spec["probes"]} == set(range(50))
            first = spec["probes"][0]
            nominal_task = (nominal_root / first["nominal_path"]).parent
            replay_task = (replay_root / first["tolerance_path"]).parent
            assert nominal_task.name == replay_task.name == task
            assert sha(nominal_task / "manifest.json") == spec["nominal_manifest_sha256"]
            assert sha(replay_task / "manifest.json") == spec["paired_manifest_sha256"]
            manifest = read(nominal_task / "manifest.json")
            nominal_rows = {row["seed"]: row for row in manifest["episodes"]}
            replay_rows = {row["seed"]: row for row in read(replay_task / "manifest.json")["episodes"]}
            assert nominal_rows.keys() == replay_rows.keys() == set(range(50))
            task_dir = stage / nominal_task.relative_to(nominal_root)
            task_dir.mkdir(parents=True)
            for name in (manifest["instruction_file"], manifest["task_metadata_file"]):
                os.link(nominal_task / name, task_dir / name)
            entries = []
            for case in spec["probes"]:
                seed = case["seed"]
                nominal = nominal_task / nominal_rows[seed]["path"]
                replay = replay_task / replay_rows[seed]["path"]
                assert nominal == nominal_root / case["nominal_path"]
                assert replay == replay_root / case["tolerance_path"]
                nominal_doc, nominal_sha = source_format.read_trajectory(nominal)
                assert nominal_sha == case["nominal_sha256"]
                nominal_label = nominal / "tolerance_labels.json"
                needs_pair = seed in selected or not nominal_label.is_file()
                if needs_pair:
                    replay_doc, replay_sha = source_format.read_trajectory(replay)
                    replay_label = replay / nominal_label.name
                    assert replay_sha == case["paired_sha256"]
                    assert sha(replay_label) == case["tolerance_label_sha256"]
                    pair = read(replay / "pair.json")
                    assert (pair["nominal_sha256"], pair["paired_sha256"]) == (nominal_sha, replay_sha)
                    assert nominal_doc["episode"]["instruction"] == replay_doc["episode"]["instruction"]
                    alignment = ("index", "video_frame_index", "action", "subtask_index")
                    for offset, (left, right) in enumerate(zip(
                        nominal_doc["trajectory"], replay_doc["trajectory"], strict=True,
                    )):
                        assert left["index"] == offset
                        assert all(left[key] == right[key] for key in alignment)
                variants = [(nominal, nominal_doc, nominal_sha, nominal_rows[seed], nominal.name, "nominal")]
                if seed in selected:
                    assert case["replay_success"]
                    assert case["direction_mask"]
                    assert case["magnitude_deg"] > 0
                    variants.append((replay, replay_doc, replay_sha, replay_rows[seed], f"{replay.name}_tol", "tolerance"))
                for source, document, digest, row, name, kind in variants:
                    destination = task_dir / name
                    destination.mkdir()
                    for filename in MEDIA_FILES:
                        os.link(source / filename, destination / filename)
                    source_label = source / nominal_label.name
                    dest_label = destination / nominal_label.name
                    if source_label.is_file():
                        os.link(source_label, dest_label)
                    else:
                        assert kind == "nominal"
                        assert needs_pair
                        label = read(replay_label)
                        assert label["source"]["nominal_sha256"] == nominal_sha
                        assert label["trajectory_sha256"] == replay_sha
                        label.update(trajectory_sha256=nominal_sha, frame_count=len(document["trajectory"]))
                        label["source"].update(
                            method="1204 DSP bounds from same-source physical replay pair",
                            paired_trajectory_sha256=replay_sha,
                            paired_label_sha256=case["tolerance_label_sha256"],
                        )
                        save(dest_label, label)
                    source_format.load_rotation_tolerance(destination, document, digest)
                    assert len(document["trajectory"]) == row["frames"] == case["frames"]
                    entries.append(dict(row, path=name, execution_variant=kind, trajectory_type=kind,
                                        trajectory_is_tolerance=kind == "tolerance", action_is_nominal=True,
                                        rotation_tolerance_supervised=True))
                    frames[kind] += row["frames"]
            assert Counter(entry["execution_variant"] for entry in entries) == {"nominal": 50, "tolerance": 10}
            save(task_dir / "manifest.json", dict(manifest, episode_count=len(entries), episodes=entries))
            print(task, flush=True)
        assert frames == {"nominal": 142290, "tolerance": 28686}
        save(stage / "raw_audit.json", {
            "status": "verified", "nominal_source": str(nominal_root), "tolerance_source": str(replay_root),
            "selection": str(selection), "selection_sha256": sha(selection),
            "episodes": {"nominal": 800, "tolerance": 160}, "frames": frames,
        })
        stage.rename(target)


def audit_export(raw, export, assets):
    def jsonlines(path):
        return [json.loads(line) for line in path.read_text().splitlines()]

    source_audit = read(raw / "raw_audit.json")
    assert source_audit["status"] == "verified"
    info = read(export / "meta/info.json")
    source_format.validate_export_info(info, joint_task_tolerance=True)
    journal = export / "meta/conversion_state.jsonl"
    planned = {}
    for manifest in raw.rglob("manifest.json"):
        for entry in read(manifest)["episodes"]:
            path = manifest.parent / entry["path"]
            source_id = f"panda:{path.relative_to(raw)}:{entry['episode_index']}:{entry['seed']}"
            planned[source_id] = (path, entry)
    by_seed = {}
    stats = {key: normalize.RunningStats() for key in ("state", "actions", "rotation_tolerance")}
    totals = Counter()
    offset = 0
    receipts = jsonlines(journal)
    episodes = jsonlines(export / "meta/episodes.jsonl")
    assert len(planned) == len(episodes) == len(receipts) == info["total_episodes"] == 960
    for index, (receipt, episode) in enumerate(zip(receipts, episodes, strict=True)):
        assert receipt["episode_index"] == episode["episode_index"] == index
        path, entry = planned.pop(receipt["source_id"])
        document, digest = source_format.read_trajectory(path)
        length = len(document["trajectory"])
        assert length == episode["length"] == entry["frames"]
        assert episode["tasks"] == [document["episode"]["instruction"]]
        fingerprint = hashlib.sha256(json.dumps(entry, sort_keys=True, ensure_ascii=False).encode())
        fingerprint.update(b"trajectory.json" + bytes.fromhex(digest))
        fingerprint.update(b"tolerance_labels.json" + bytes.fromhex(sha(path / "tolerance_labels.json")))
        assert fingerprint.hexdigest() == receipt["source_sha256"]
        relative = info["data_path"].format(episode_chunk=index // info["chunks_size"], episode_index=index)
        parquet = pq.ParquetFile(export / relative)
        assert {"image", "wrist_image"} <= set(parquet.schema_arrow.names)
        columns = [*stats, "trajectory_is_tolerance", "frame_index", "index", "episode_index"]
        rows = parquet.read(columns=columns).to_pydict()
        kind = entry["execution_variant"]
        assert rows["frame_index"] == list(range(length))
        assert rows["index"] == list(range(offset, offset + length))
        assert rows["episode_index"] == [index] * length
        np.testing.assert_array_equal(np.asarray(rows["trajectory_is_tolerance"]).reshape(-1), int(kind == "tolerance"))
        np.testing.assert_array_equal(np.asarray(rows["actions"], dtype=np.float32),
                                      np.asarray([frame["action"] for frame in document["trajectory"]], dtype=np.float32))
        np.testing.assert_array_equal(np.asarray(rows["rotation_tolerance"], dtype=np.float32),
                                      source_format.load_rotation_tolerance(path, document, digest))
        key = (path.parent.name, entry["seed"])
        variants = by_seed.setdefault(key, {})
        assert kind not in variants
        variants[kind] = {"episode": index, "start": offset, "frames": length}
        totals[kind] += length
        offset += length
        if kind == "nominal":
            chunk = np.minimum(np.arange(length)[:, None] + np.arange(16), length - 1)
            for name, statistic in stats.items():
                values = np.asarray(rows[name], dtype=np.float32)
                assert np.isfinite(values).all()
                statistic.update(values if name == "state" else values[chunk])
    assert not planned
    assert offset == info["total_frames"]
    assert len(by_seed) == 800
    assert totals == source_audit["frames"] == {"nominal": 142290, "tolerance": 28686}
    per_task = Counter(task for (task, _), pair in by_seed.items() if "tolerance" in pair)
    assert len(per_task) == 16
    assert set(per_task.values()) == {10}
    state, action, tolerance = [stat.get_statistics() for stat in stats.values()]
    normalize.save(assets, {"state": state, "actions": normalize.NormStats(**{
        field.name: np.concatenate([getattr(action, field.name), getattr(tolerance, field.name)])
        for field in dataclasses.fields(action)
    })})
    rows = [dict(task=task, seed=seed, **pair) for (task, seed), pair in sorted(by_seed.items())]
    temporary = export / "meta/flow_alignment.json.pending"
    save(temporary, {
        "version": 1, "status": "verified", "journal_sha256": sha(journal),
        "raw_audit_sha256": sha(raw / "raw_audit.json"), "frames": totals, "rows": rows,
    })
    temporary.replace(export / "meta/flow_alignment.json")
    print({"total_frames": offset, "variants": dict(totals)}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    stage = commands.add_parser("stage")
    for name in ("selection", "nominal", "tolerance", "raw"):
        stage.add_argument(name, type=Path)
    audit = commands.add_parser("audit")
    for name in ("raw", "export", "assets"):
        audit.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.command == "stage":
        stage_raw(args.selection.resolve(), args.nominal.resolve(), args.tolerance.resolve(), args.raw.resolve())
    else:
        audit_export(args.raw, args.export, args.assets)


if __name__ == "__main__":
    main()
