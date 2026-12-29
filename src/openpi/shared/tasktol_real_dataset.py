"""LeRobot contract for action-merged real Panda demonstrations with TaskTol labels."""

from typing import Any

from openpi.shared import franka_mujoco_dataset

SOURCE_SCHEMA = "franka.action_merged.v1"
LABEL_SCHEMA = "tasktol_real_rotation_tolerance/1.0"
LABEL_MANIFEST_SCHEMA = "tasktol_real_rotation_tolerance_manifest/1.0"
REPO_ID = "caozilin/tasktol_5x20_nom"
FPS = 10
IMAGE_SIZE = 224
PHASES = franka_mujoco_dataset.PHASES
LABELED_PHASES = franka_mujoco_dataset.LABELED_PHASES
ROTATION_TOLERANCE_ORDER = franka_mujoco_dataset.ROTATION_TOLERANCE_ORDER


def features() -> dict[str, dict[str, Any]]:
    image = {"dtype": "image", "shape": (IMAGE_SIZE, IMAGE_SIZE, 3), "names": ["height", "width", "channel"]}
    return {
        "image": dict(image),
        "wrist_image": dict(image),
        "state": {
            "dtype": "float32",
            "shape": (7,),
            "names": ["x", "y", "z", "rx", "ry", "rz", "finger_position"],
        },
        "actions": {
            "dtype": "float32",
            "shape": (7,),
            "names": ["dx", "dy", "dz", "drx", "dry", "drz", "gripper_command"],
        },
        "rotation_tolerance": {
            "dtype": "float32",
            "shape": (6,),
            "names": list(ROTATION_TOLERANCE_ORDER),
        },
        **{
            name: {"dtype": "int64", "shape": (1,), "names": [name]}
            for name in ("robot_id", "phase", "subtask_index", "trajectory_is_tolerance", "source_frame_index")
        },
    }


def export_metadata() -> dict[str, Any]:
    return {
        "source_schema": SOURCE_SCHEMA,
        "joint_task_tolerance": True,
        "tolerance_labels": {
            "schema": LABEL_SCHEMA,
            "units": "rad",
            "order": list(ROTATION_TOLERANCE_ORDER),
            "frame_axis": "gravity_aligned_realtime_nominal",
            "coordinate_convention": "fixed_axis_xyz_rpy",
            "reference": "transported_stage_reference",
            "assignment": "half_open_ranges_in_action_merged_frames",
            "strict_phases": ["grasp", "release"],
        },
        "source_cameras": {"image": "cam1.mp4", "wrist_image": "cam2.mp4"},
        "source_actions": "data.json:frames[*].action",
    }


def paired_export_metadata(*, replay: bool) -> dict[str, Any]:
    """Describe v2 supervision on action-merged demonstrations or their real replays."""
    meta = export_metadata()
    convention = franka_mujoco_dataset.PHASE_DEPENDENT_TOLERANCE_CONVENTION
    meta["tolerance_labels"].update(
        schema="tasktol_real_rotation_tolerance/2.0",
        coordinate_convention=convention,
        rotation_composition=franka_mujoco_dataset.TOLERANCE_COMPOSITIONS[convention],
        reference="realtime_nominal",
    )
    meta["observation_source_schema"] = "franka.episode.v2" if replay else SOURCE_SCHEMA
    meta["observation_variant"] = "processed" if replay else "action_merged"
    meta["trajectory_is_tolerance"] = replay
    return meta


def validate_export_info(info: dict[str, Any]) -> None:
    expected_meta = export_metadata()
    expected_fields = features()
    if "observation_source_schema" in info:
        replay = info.get("trajectory_is_tolerance")
        if not isinstance(replay, bool):
            raise ValueError("Expected a boolean trajectory_is_tolerance for paired TaskTol data")
        expected_meta = paired_export_metadata(replay=replay)
        if replay:
            expected_fields["recorded_rotation_tolerance"] = expected_fields["rotation_tolerance"]
    if info.get("fps") != FPS or any(info.get(key) != value for key, value in expected_meta.items()):
        raise ValueError("Incompatible real TaskTol export metadata; reconvert the labeled demonstrations")
    fields = info.get("features", {})
    for name, expected in expected_fields.items():
        stored = fields.get(name, {})
        if (
            stored.get("dtype") != expected["dtype"]
            or tuple(stored.get("shape", ())) != expected["shape"]
            or stored.get("names") != expected["names"]
        ):
            raise ValueError(f"Expected TaskTol LeRobot feature {name}: {expected}, got {stored}")
