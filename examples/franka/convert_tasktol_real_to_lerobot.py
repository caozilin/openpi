"""Convert action-merged nominal Panda recordings and TaskTol sidecar labels to LeRobot.

Run with the project environment. The default directories point to the audited
TaskTol 5x20 recordings and the versioned relative-clearance annotation set.
"""

from collections.abc import Iterator, Sequence
import contextlib
import dataclasses
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile
from typing import Any

import cv2
import numpy as np
from openpi_client import image_tools

from openpi.shared import tasktol_real_dataset as format_spec

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/TaskTol_5*20_nom"
ANNOTATIONS = ROOT / "data/annotations/TaskTol_5*20_nom/rotation_relative5mm_eps0p1mm_20261122"
OUTPUT = ROOT / "data/lerobot" / format_spec.REPO_ID
EPISODE_PATTERN = re.compile(r"([a-z0-9_]+)/epo_([1-9][0-9]*)")
PHASE_IDS = {phase: index for index, phase in enumerate(format_spec.PHASES)}


@dataclasses.dataclass(frozen=True)
class Episode:
    source_id: str
    source: Path
    source_sha256: str
    label_sha256: str
    prompt: str
    states: np.ndarray
    actions: np.ndarray
    tolerances: np.ndarray
    phases: np.ndarray
    subtask_indices: np.ndarray
    source_frame_indices: np.ndarray

    @property
    def frame_count(self) -> int:
        return len(self.actions)


def _read_json(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return value, hashlib.sha256(raw).hexdigest()


def _vector(value: Any, size: int, *, name: str, path: Path) -> np.ndarray:
    result = np.asarray(value, dtype=np.float32)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{path}: expected a finite {size}-vector for {name}")
    return result


def _expand_labels(
    labels: dict[str, Any],
    frames: list[dict[str, Any]],
    path: Path,
) -> np.ndarray:
    values = np.empty((len(frames), 6), dtype=np.float32)
    cursor = 0
    for segment in labels["segments"]:
        start, end = segment["start"], segment["end"]
        if type(start) is not int or type(end) is not int or start != cursor or not start < end <= len(frames):
            raise ValueError(f"{path}: tolerance ranges must cover each frame exactly once")
        phase = segment["phase"]
        if phase not in PHASE_IDS:
            raise ValueError(f"{path}: invalid phase {phase!r}")
        expected_phase = (phase, segment["subtask_occurrence"])
        if any((frame["phase"], frame["subtask_occurrence"]) != expected_phase for frame in frames[start:end]):
            raise ValueError(f"{path}: tolerance segment [{start}, {end}) disagrees with the source phase")
        row = _vector(segment["rotation_tolerance_rad"], 6, name="rotation_tolerance_rad", path=path)
        if np.any(row < 0) or np.any(row > np.float32(np.pi / 6)):
            raise ValueError(f"{path}: invalid directional tolerance at frame {start}")
        if phase in format_spec.LABELED_PHASES:
            if segment["status"] != "labeled" or not np.array_equal(row, np.asarray(labels[phase], dtype=np.float32)):
                raise ValueError(f"{path}: missing or inconsistent {phase} tolerance label")
        elif segment["status"] != "strict" or np.any(row != 0):
            raise ValueError(f"{path}: {phase} requires an explicit zero tolerance")
        values[start:end] = row
        cursor = end
    if cursor != len(frames):
        raise ValueError(f"{path}: tolerance segments cover {cursor} of {len(frames)} frames")
    return values


@contextlib.contextmanager
def _video(path: Path, count: int) -> Iterator[cv2.VideoCapture]:
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        if not capture.isOpened():
            raise ValueError(f"{path}: could not open video")
        if not math.isclose(capture.get(cv2.CAP_PROP_FPS), format_spec.FPS, abs_tol=1e-6):
            raise ValueError(f"{path}: expected {format_spec.FPS} fps")
        if int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != count:
            raise ValueError(f"{path}: expected {count} encoded frames")
        yield capture
    finally:
        capture.release()


def _prepare_episode(
    raw_dir: Path,
    annotation_dir: Path,
    source_id: str,
    task: str,
    raw_entry: dict[str, Any],
    annotation_entry: dict[str, Any],
    request_sha256: str,
) -> Episode:
    source = raw_dir / source_id / "data.json"
    label = annotation_dir / source_id / "tolerance_labels.json"
    data, data_sha = _read_json(source)
    labels, label_sha = _read_json(label)
    frames = data["frames"]
    count = len(frames)
    if (
        data["dataset_schema"] != format_spec.SOURCE_SCHEMA
        or data["dataset_variant"] != "action_merged"
        or data["task_name"] != task
        or data["collect_hz"] != format_spec.FPS
        or data["session_config"].get("nominal_recording") is not True
        or not count
        or data["num_frames"] != count
        or raw_entry["output_frames"] != count
    ):
        raise ValueError(f"{source}: inconsistent nominal recording metadata")
    if (
        annotation_entry["status"] != "labeled"
        or annotation_entry["episode"] != source_id
        or annotation_entry["task"] != task
        or annotation_entry["frames"] != count
        or annotation_entry["source_data_sha256"] != data_sha
        or annotation_entry["label_sha256"] != label_sha
        or labels["schema"] != format_spec.LABEL_SCHEMA
        or labels["episode_id"] != source_id
        or labels["task"] != task
        or labels["frame_count"] != count
        or labels["source_data_sha256"] != data_sha
        or labels["request_sha256"] != request_sha256
        or labels["units"] != "rad"
        or labels["rotation_tolerance_order"] != list(format_spec.ROTATION_TOLERANCE_ORDER)
    ):
        raise ValueError(f"{label}: label coverage, identity or checksum does not match {source}")

    prompt = data["prompt"]
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"{source}: missing task instruction")

    states = np.empty((count, 7), dtype=np.float32)
    actions = np.empty((count, 7), dtype=np.float32)
    indices = data["processing"]["source_head_indices"]
    if len(indices) != count or any(type(i) is not int or i < 0 for i in indices) or sorted(set(indices)) != indices:
        raise ValueError(f"{source}: invalid source frame index mapping")
    for index, (frame, source_index) in enumerate(zip(frames, indices, strict=True)):
        if (
            frame["source_frame_index"] != source_index
            or not frame["action_merge"]["source_indices"]
            or frame["action_merge"]["source_indices"][0] != source_index
            or any(
                frame["camera_observations"][cam]["source_video_frame_index"] != source_index
                for cam in ("cam1", "cam2")
            )
            or frame["tolerance_enabled"] is not False
            or frame["invalid_reason"] is not None
        ):
            raise ValueError(f"{source}: invalid camera/action alignment or non-nominal frame at {index}")
        observed = _vector(frame["state"], 8, name="state", path=source)
        width = float(frame["gripper"]["width_m"])
        if not (0 <= width <= 0.085) or not np.allclose(observed[6:], [width / 2, -width / 2], rtol=0, atol=1e-6):
            raise ValueError(f"{source}: inconsistent finger positions at frame {index}")
        states[index, :6] = observed[:6]
        states[index, 6] = width / 2
        actions[index] = _vector(frame["action"], 7, name="action", path=source)
        if actions[index, 6] not in (-1, 1):
            raise ValueError(f"{source}: invalid open/close action at frame {index}")

    tolerance = _expand_labels(labels, frames, label)
    phases = np.asarray([PHASE_IDS[frame["phase"]] for frame in frames], dtype=np.int64)
    subtasks = [frame["subtask_index"] for frame in frames]
    if any(type(index) is not int or index < 0 for index in subtasks):
        raise ValueError(f"{source}: invalid subtask index")
    for filename in format_spec.export_metadata()["source_cameras"].values():
        with _video(source.parent / filename, count):
            pass
    return Episode(
        source_id,
        source,
        data_sha,
        label_sha,
        prompt,
        states,
        actions,
        tolerance,
        phases,
        np.asarray(subtasks, dtype=np.int64),
        np.asarray(indices, dtype=np.int64),
    )


def _prepare(
    raw_dir: Path,
    annotation_dir: Path,
    selected: Sequence[str],
) -> tuple[list[Episode], dict[str, Any]]:
    raw_manifest, raw_sha = _read_json(raw_dir / "manifest.json")
    label_manifest, label_sha = _read_json(annotation_dir / "manifest.json")
    contract = format_spec.export_metadata()["tolerance_labels"]
    if (
        raw_manifest["schema"] != format_spec.SOURCE_SCHEMA
        or label_manifest["schema"] != format_spec.LABEL_MANIFEST_SCHEMA
        or label_manifest["source_manifest_sha256"] != raw_sha
        or label_manifest["rotation_tolerance_order"] != contract["order"]
        or label_manifest["units"] != contract["units"]
        or label_manifest["reference"] != contract["reference"]
        or label_manifest["frame_axis"] != contract["frame_axis"]
        or label_manifest["rotation_convention"] != contract["coordinate_convention"]
        or label_manifest["frame_range_basis"] != "zero-based, half-open, action-merged frames"
    ):
        raise ValueError("The annotation manifest does not match the real TaskTol source and coordinate contract")
    raw_episodes, label_episodes = raw_manifest["episodes"], label_manifest["episodes"]
    if not raw_episodes or set(raw_episodes) != set(label_episodes):
        raise ValueError("Raw and annotation manifest episode IDs differ")
    keys = list(selected) if selected else list(raw_episodes)
    if len(set(keys)) != len(keys) or set(keys) - set(raw_episodes):
        raise ValueError("Requested episode IDs must be unique members of the source manifest")
    validated = []
    for source_id in keys:
        match = EPISODE_PATTERN.fullmatch(source_id)
        if match is None:
            raise ValueError(f"Invalid source episode ID {source_id!r}")
        validated.append((match.group(1), int(match.group(2)), source_id))
    episodes = [
        _prepare_episode(
            raw_dir,
            annotation_dir,
            source_id,
            task,
            raw_episodes[source_id],
            label_episodes[source_id],
            label_manifest["request_sha256"],
        )
        for task, _, source_id in sorted(validated)
    ]
    provenance = {
        "raw_manifest_sha256": raw_sha,
        "label_manifest_sha256": label_sha,
        "label_request_sha256": label_manifest["request_sha256"],
        "label_policy": label_manifest["label_policy"],
    }
    return episodes, provenance


def _frames(episode: Episode) -> Iterator[dict[str, Any]]:
    cameras = format_spec.export_metadata()["source_cameras"]
    with contextlib.ExitStack() as stack:
        videos = {
            feature: stack.enter_context(_video(episode.source.parent / filename, episode.frame_count))
            for feature, filename in cameras.items()
        }
        for index in range(episode.frame_count):
            images = {}
            for feature, video in videos.items():
                ok, bgr = video.read()
                if not ok:
                    raise ValueError(f"{episode.source}: failed to decode {cameras[feature]} at frame {index}")
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                images[feature] = image_tools.resize_with_pad(rgb, format_spec.IMAGE_SIZE, format_spec.IMAGE_SIZE)
            yield {
                **images,
                "state": episode.states[index],
                "actions": episode.actions[index],
                "rotation_tolerance": episode.tolerances[index],
                "phase": episode.phases[index : index + 1],
                "subtask_index": episode.subtask_indices[index : index + 1],
                "source_frame_index": episode.source_frame_indices[index : index + 1],
                "robot_id": np.zeros(1, dtype=np.int64),
                "trajectory_is_tolerance": np.zeros(1, dtype=np.int64),
                "task": episode.prompt,
            }
        for feature, video in videos.items():
            if video.read()[0]:
                raise ValueError(f"{episode.source}: {cameras[feature]} contains extra frames")


def main(
    *,
    raw_dir: Path = RAW,
    annotation_dir: Path = ANNOTATIONS,
    output_dir: Path = OUTPUT,
    repo_id: str = format_spec.REPO_ID,
    episodes: tuple[str, ...] = (),
    validate_only: bool = False,
) -> None:
    """Validate sources and export a local LeRobot dataset. Specify episodes for a smoke export."""
    raw_dir, annotation_dir, output_dir = (p.expanduser().resolve() for p in (raw_dir, annotation_dir, output_dir))
    planned, provenance = _prepare(raw_dir, annotation_dir, episodes)
    frame_count = sum(episode.frame_count for episode in planned)
    print(f"Validated {len(planned)} episodes and {frame_count:,} frames", flush=True)
    if validate_only:
        return
    if output_dir.is_relative_to(raw_dir) or output_dir.is_relative_to(annotation_dir):
        raise ValueError("Use a separate output directory for the LeRobot export")
    if output_dir.exists():
        raise FileExistsError(f"LeRobot output already exists: {output_dir}")

    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.common.datasets.utils import write_info

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output_dir.name}-", dir=output_dir.parent) as temporary:
        staged = Path(temporary) / "dataset"
        dataset = LeRobotDataset.create(
            repo_id=repo_id,
            root=staged,
            fps=format_spec.FPS,
            robot_type="panda",
            features=format_spec.features(),
            use_videos=False,
            image_writer_threads=4,
        )
        index_rows = []
        try:
            for index, episode in enumerate(planned):
                # The SDK's Parquet writer retains an in-memory Arrow view; the
                # previously saved episodes can be released before adding rows.
                dataset.hf_dataset = dataset.create_hf_dataset()
                with contextlib.closing(_frames(episode)) as frames:
                    for frame in frames:
                        dataset.add_frame(frame)
                dataset.save_episode()
                index_rows.append(
                    {
                        "episode_index": index,
                        "source_id": episode.source_id,
                        "length": episode.frame_count,
                        "task": episode.prompt,
                        "source_data_sha256": episode.source_sha256,
                        "tolerance_label_sha256": episode.label_sha256,
                    }
                )
                print(f"[{index + 1}/{len(planned)}] {episode.source_id}: {episode.frame_count} frames", flush=True)
        finally:
            dataset.stop_image_writer()
        if dataset.meta.total_episodes != len(planned) or dataset.meta.total_frames != frame_count:
            raise RuntimeError("Saved LeRobot episode/frame counts differ from the conversion plan")
        dataset.meta.info.update(format_spec.export_metadata())
        format_spec.validate_export_info(dataset.meta.info)
        write_info(dataset.meta.info, staged)
        (staged / "meta/tasktol_conversion.json").write_text(
            json.dumps({**provenance, "episodes": index_rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if output_dir.exists():
            raise FileExistsError(f"LeRobot output already exists: {output_dir}")
        staged.rename(output_dir)
    print(f"Export complete: {output_dir}", flush=True)


if __name__ == "__main__":
    import tyro

    tyro.cli(main)
