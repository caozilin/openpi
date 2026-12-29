"""Panda SPAR nominal-reference training and serving format."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import re
import time
from typing import TYPE_CHECKING, Any

from PIL import Image

if TYPE_CHECKING:
    import torch

THINK_END = "\n</think>\n\n"
TURN_END = "<|im_end|>"
GEN_PROMPT_THINK = "<|im_start|>assistant\n<think>\n"
IMAGE_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"
DEFAULT_TURN_REMINDER = (
    "The current camera frames follow. End your response with one json block containing the next action."
)

TASKTOL_SYSTEM_PROMPT_TEMPLATE = 'You control a Panda robot. Each turn shows RGB images from front_view and wrist_camera. Positions and widths are in centimeters. Fixed-axis roll, pitch and yaw are in radians in the robot base frame.\n\n## ACTION\n\nPredict one change from the previous NOMINAL waypoint to the next nominal waypoint. The first reference is the starting pose. Use the camera views, previous actions and current state. ee_cm and width_cm give measured TCP xyz and finger aperture. closed_cmd is the previous gripper command (1 closed, 0 open). nominal_cm is reference xyz. nominal_R6 gives columns 1 and 2 of the reference rotation in order. ee_minus_nominal_rotvec_rad represents R_measured times R_nominal transpose in base axes. Use only the nominal reference as the action origin. A zero arm change holds the nominal reference.\nInclude arm fields x, y, z, roll, pitch, yaw and gripper field width. Positive width opens, negative closes, zero maintains the command.\nInclude rotation_tolerance with rx, ry and rz. Each pair [negative, positive] contains nonnegative angular limits in radians in the task tolerance frame. Zero locks that direction. Keep nominal motion independent of released rotation.\nEnd your response with one fenced json block and nothing after it.\n\n## TASK\n\n{instruction}'
CAMERA_NAMES = ("front_view","wrist_camera")
PROMPT_SCHEMA_VERSION = "panda16_spar_nominal_delta_v6_cubic_tol"
_JSON_BLOCK_RE = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)


def parse_tasktol_action_json(text: str) -> dict[str, Any]:
    """Validate nominal delta, gripper command and signed rotation bounds."""
    m = _JSON_BLOCK_RE.search(text)
    raw = m.group(1) if m else text.strip()
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object, got {type(parsed).__name__}")
    if set(parsed) != {"arm", "gripper", "rotation_tolerance"}:
        raise ValueError("Expected arm, gripper and rotation tolerance")
    if set(parsed["arm"]) != {"x","y","z","roll","pitch","yaw"} or set(parsed["gripper"]) != {"width"}:
        raise ValueError("Expected six arm values and width")
    import math
    if any(type(x) not in (int,float) or not math.isfinite(x) for part in (parsed["arm"],parsed["gripper"]) for x in part.values()):
        raise ValueError("Expected finite numeric fields")
    rt=parsed["rotation_tolerance"]
    if not isinstance(rt,dict) or set(rt)!={"rx","ry","rz"}:raise ValueError("Expected three pairs")
    for pair in rt.values():
        if not isinstance(pair,list) or len(pair)!=2 or any(type(x) not in (int,float) or not math.isfinite(x) or x<0 for x in pair):
            raise ValueError("Invalid pair of angular limits")
    return parsed


def build_tasktol_system_prompt(raw_task, *, mirror_instruction=False):
    if mirror_instruction:
        raise ValueError("Panda tasks are not mirrored")
    return TASKTOL_SYSTEM_PROMPT_TEMPLATE.replace("{instruction}", raw_task.strip())


def format_user_text(state):
    shape={"ee_cm":3,"nominal_cm":3,"nominal_R6":6,"ee_minus_nominal_rotvec_rad":3}
    if not isinstance(state,dict) or set(state)!=set(shape)|{"width_cm","closed_cmd"}:
        raise ValueError("Missing or invalid measured and nominal state")
    if state["closed_cmd"] not in (0,1) or any(len(state[k])!=n for k,n in shape.items()):
        raise ValueError("Invalid state dimensions")
    if any(type(x) not in (int,float) for k in shape for x in state[k]) or type(state["width_cm"]) not in (int,float):
        raise ValueError("Only finite numeric state values are accepted")
    return "State " + json.dumps(state,allow_nan=False,separators=(",",":")) + "\n" + DEFAULT_TURN_REMINDER


def format_think_assistant_segment(raw_think_answer: str) -> str:
    if not raw_think_answer.startswith("<think>\n"):
        raise ValueError(f"Expected '<think>\\n' prefix, got: {raw_think_answer[:40]!r}")
    thought, action = raw_think_answer.removeprefix("<think>\n").split("\n</think>\n", 1)
    thought = thought.strip()
    action = action.strip()
    if not thought:
        raise ValueError("Empty thought in think-only mode")
    if not (action.startswith("```json") and action.endswith("```")):
        raise ValueError(f"Invalid fenced json action: {action[:60]!r}")
    return thought + THINK_END + action + TURN_END


def _build_first_turn_messages(system_prompt: str, state: dict[str, Any]) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [{"type": "text", "text": format_user_text(state)}]
    for cam in CAMERA_NAMES:
        content.append({"type": "text", "text": f"[{cam}]"})
        content.append({"type": "image"})
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content},
    ]


def _render_subsequent_user_turn(state: dict[str, Any]) -> str:
    parts = [format_user_text(state)]
    for cam in CAMERA_NAMES:
        parts.append(f"[{cam}]")
        parts.append(IMAGE_PLACEHOLDER)
    rendered = "".join(parts).strip()
    return f"\n<|im_start|>user\n{rendered}{TURN_END}\n{GEN_PROMPT_THINK}"


def verify_template_parity(processor: Any) -> None:
    """Assert fast O(T) multi-turn rendering matches apply_chat_template byte-for-byte."""
    dummy_state = dict(ee_cm=[30,0,98], width_cm=8, closed_cmd=0, nominal_cm=[30,0,98], nominal_R6=[1,0,0,0,-1,0], ee_minus_nominal_rotvec_rad=[0,0,0])
    sys_prompt = build_tasktol_system_prompt("pick up the left bowl")
    msgs2 = _build_first_turn_messages(sys_prompt, dummy_state)
    first = processor.apply_chat_template(msgs2, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    if not first.endswith(GEN_PROMPT_THINK):
        raise ValueError(f"Unexpected generation prompt suffix: {first[-60:]!r}")
    msgs4 = [
        *msgs2,
        {"role": "assistant", "content": "```json\n{}\n```", "reasoning_content": "move."},
        msgs2[1],
    ]
    after = processor.apply_chat_template(msgs4, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    after_turn_end = after.find(TURN_END, len(first) - len(GEN_PROMPT_THINK))
    expected_turn2 = after[after_turn_end + len(TURN_END) :]
    fast_turn2 = _render_subsequent_user_turn(dummy_state)
    if fast_turn2 != expected_turn2:
        raise ValueError(f"Fast template mismatch:\nfast={fast_turn2!r}\nexpected={expected_turn2!r}")


def build_episode_segments(
    processor: Any,
    record: dict[str, Any],
    *,
    image_tokens_per_frame: int = 192,
    mirror_instruction: bool = False,
) -> tuple[list[str], list[int]]:
    """Build O(T) text segments (with expanded <|image_pad|>) and per-segment loss flags."""
    if record.get("rule_version") != PROMPT_SCHEMA_VERSION or any("state" not in turn for turn in record["turns"]) or record["camera_resolution"] != [512,384]:
        raise ValueError("Expected the state-conditioned Panda nominal-delta training view")
    turns = record["turns"]
    masked_turns = {int(i) for i in record.get("masked_turns", [])}
    sys_prompt = build_tasktol_system_prompt(record["task"], mirror_instruction=mirror_instruction)
    first_msgs = _build_first_turn_messages(sys_prompt, turns[0]["state"])
    first_text = processor.apply_chat_template(
        first_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    img_tok = processor.image_token
    expanded_img = img_tok * image_tokens_per_frame
    assert first_text.count(img_tok) == len(CAMERA_NAMES)

    seg_texts: list[str] = [first_text.replace(img_tok, expanded_img)]
    seg_trained: list[int] = [0]

    for idx, turn in enumerate(turns):
        seg_texts.append(format_think_assistant_segment(turn["assistant"]["think"]))
        seg_trained.append(0 if idx in masked_turns else 1)
        if idx + 1 < len(turns):
            u_text = _render_subsequent_user_turn(turns[idx+1]["state"])
            assert u_text.count(img_tok) == len(CAMERA_NAMES)
            seg_texts.append(u_text.replace(img_tok, expanded_img))
            seg_trained.append(0)

    return seg_texts, seg_trained


def _decode_rgb(raw_bytes: bytes, expected_size: tuple[int, int]) -> Image.Image:
    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB")
        if rgb.size != expected_size:
            raise ValueError(f"Expected image size {expected_size}, got {rgb.size}")
        return rgb


def encode_episode(
    processor: Any,
    dataset_root: Path,
    record: dict[str, Any],
    *,
    camera_resolution: tuple[int, int] = (512, 384),
    mirror_instruction: bool = False,
    decode_workers: int = 8,
) -> dict[str, Any]:
    """Load all native 512x384 dual-view images and tokenize one full episode."""
    import pyarrow.parquet as pq
    import torch
    patch = int(processor.image_processor.patch_size)
    merge = int(processor.image_processor.merge_size)
    w, h = camera_resolution
    expected_grid = (1, h // patch, w // patch)
    image_tokens_per_frame = (h // (patch * merge)) * (w // (patch * merge))

    if record.get("rule_version") != PROMPT_SCHEMA_VERSION or any("state" not in turn for turn in record["turns"]) or record["camera_resolution"] != [512,384]:
        raise ValueError("Expected the state-conditioned Panda nominal-delta training view")
    turns = record["turns"]
    cols = record["camera_columns"]
    assert cols == ["image", "wrist_image"], cols

    with pq.ParquetFile(dataset_root / record["parquet"]) as pf:
        table = pf.read(columns=cols)

    raw_blobs: list[bytes] = []
    for turn in turns:
        row_idx = int(turn["frame"])
        for col in cols:
            raw_blobs.append(table[col][row_idx].as_py()["bytes"])

    if decode_workers > 1 and len(raw_blobs) >= 4:
        with ThreadPoolExecutor(max_workers=min(decode_workers, len(raw_blobs))) as pool:
            images = list(pool.map(lambda b: _decode_rgb(b, camera_resolution), raw_blobs))
    else:
        images = [_decode_rgb(b, camera_resolution) for b in raw_blobs]

    vision_all = processor.image_processor(images=images, return_tensors="pt")
    grid_thw = vision_all["image_grid_thw"]
    if grid_thw.shape[0] != len(images) or not all(tuple(r) == expected_grid for r in grid_thw.tolist()):
        raise ValueError(f"Unexpected image_grid_thw: {grid_thw[:4].tolist()} (count={grid_thw.shape[0]})")

    seg_texts, seg_trained = build_episode_segments(
        processor, record, image_tokens_per_frame=image_tokens_per_frame, mirror_instruction=mirror_instruction
    )
    encoded = processor.tokenizer(seg_texts, add_special_tokens=False)["input_ids"]
    input_ids: list[int] = []
    loss_mask: list[int] = []
    for ids, trained in zip(encoded, seg_trained, strict=True):
        input_ids.extend(ids)
        loss_mask.extend([trained] * len(ids))

    input_ids_t = torch.tensor(input_ids, dtype=torch.long)
    loss_mask_t = torch.tensor(loss_mask, dtype=torch.bool)
    img_pad_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    mm_token_type_ids = (input_ids_t == img_pad_id).long()
    assert int(mm_token_type_ids.sum().item()) == len(images) * image_tokens_per_frame

    return {
        "input_ids": input_ids_t,
        "loss_mask": loss_mask_t,
        "mm_token_type_ids": mm_token_type_ids,
        "pixel_values": vision_all["pixel_values"].to(torch.bfloat16),
        "image_grid_thw": grid_thw,
    }


def index_episode_lengths(
    processor: Any,
    records: list[dict[str, Any]],
    labels_sha256: str,
    cache_path: Path,
    *,
    camera_resolution: tuple[int, int] = (512, 384),
    mirror_instruction: bool = False,
) -> list[dict[str, int]]:
    """Compute and cache exact full-episode total & supervised token counts."""
    patch = int(processor.image_processor.patch_size)
    merge = int(processor.image_processor.merge_size)
    w, h = camera_resolution
    image_tokens_per_frame = (h // (patch * merge)) * (w // (patch * merge))
    signature = {
        "labels_sha256": labels_sha256,
        "schema_version": PROMPT_SCHEMA_VERSION,
        "camera_resolution": [w, h],
        "image_tokens_per_frame": image_tokens_per_frame,
        "mirror_instruction": mirror_instruction,
        "mode": "think_only",
    }
    if cache_path.is_file():
        saved = json.loads(cache_path.read_text())
        if saved.get("signature") == signature and len(saved.get("episodes", [])) == len(records):
            return saved["episodes"]

    verify_template_parity(processor)
    t0 = time.perf_counter()
    rows: list[dict[str, int]] = []
    for idx, rec in enumerate(records):
        seg_texts, seg_trained = build_episode_segments(
            processor, rec, image_tokens_per_frame=image_tokens_per_frame, mirror_instruction=mirror_instruction
        )
        lens = processor.tokenizer(seg_texts, add_special_tokens=False, return_length=True)["length"]
        total_tok = sum(lens)
        asst_tok = sum(l for l, tr in zip(lens, seg_trained, strict=True) if tr)
        rows.append(
            {
                "index": idx,
                "episode": int(rec["episode"]),
                "observation_source": int(rec["observation_source"]),
                "turns": len(rec["turns"]),
                "images": 2 * len(rec["turns"]),
                "total_tokens": int(total_tok),
                "assistant_tokens": int(asst_tok),
            }
        )
    tmp = cache_path.with_suffix(f".{os.getpid()}.tmp")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps({"signature": signature, "episodes": rows}, indent=2) + "\n")
    tmp.replace(cache_path)
    print(f"Indexed {len(rows)} episodes in {time.perf_counter() - t0:.2f}s -> {cache_path}", flush=True)
    return rows
