"""Bridge one local Panda V6 engine to the Franka WebSocket client."""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import math
import uuid

import numpy as np
from scipy.spatial.transform import Rotation

from examples.franka import real_server as wire


def rotation(value):
    r = wire.array(value, (3, 3))
    if not np.allclose(r.T @ r, np.eye(3), atol=1e-6, rtol=0) or np.linalg.det(r) < 0:
        raise ValueError("Invalid orientation")
    return r


def state_for_model(snapshot):
    def rounded(x, n):
        return [round(float(v), n) or 0 for v in x]

    r0 = rotation(snapshot["nominal_R"])
    r = rotation(snapshot["measured_R"])
    width, closed = snapshot["width_m"], snapshot["closed_cmd"]
    if type(width) not in (int, float) or not 0 <= width <= 0.08001 or type(closed) is not int or closed not in (0, 1):
        raise ValueError("Invalid gripper state")
    return {
        "ee_cm": rounded(100 * wire.array(snapshot["measured_m"], (3,)), 2),
        "width_cm": round(width * 100, 2) or 0,
        "closed_cmd": closed,
        "nominal_cm": rounded(100 * wire.array(snapshot["nominal_m"], (3,)), 2),
        "nominal_R6": rounded(r0[:, :2].T.flatten(), 4),
        "ee_minus_nominal_rotvec_rad": rounded(Rotation.from_matrix(r @ r0.T).as_rotvec(), 4),
    }


def _unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Repeated action key")
    return dict(pairs)


def decode(text, snapshot):
    # Keep the V6 fixed-axis Euler branch, including its gimbal-lock convention.
    from spar.data_engine.robodesk import matrix_to_rpy
    from spar.data_engine.robodesk import rpy_to_matrix

    prefix, sep, action = text.partition("\n</think>\n")
    action = action.strip()
    if (
        not sep
        or not prefix.startswith("<think>\n")
        or not prefix[8:].strip()
        or not action.startswith("```json")
        or not action.endswith("```")
    ):
        raise ValueError("Expected a complete V6 action")
    obj = json.loads(action[7:-3], object_pairs_hook=_unique)
    keys = ("x", "y", "z", "roll", "pitch", "yaw")
    if (
        set(obj) != {"arm", "gripper", "rotation_tolerance"}
        or set(obj["arm"]) != set(keys)
        or set(obj["gripper"]) != {"width"}
        or set(obj["rotation_tolerance"]) != {"rx", "ry", "rz"}
    ):
        raise ValueError("Wrong action keys")
    arm = [obj["arm"][k] for k in keys]
    width = obj["gripper"]["width"]
    bounds = []
    for key in ("rx", "ry", "rz"):
        pair = obj["rotation_tolerance"][key]
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("Expected a signed pair")
        bounds.extend(pair)
    if not all(type(x) in (float, int) and math.isfinite(x) for x in [*arm, width, *bounds]):
        raise ValueError("Non-numeric output")
    if min(bounds) < 0 or max(bounds) > math.pi / 6 or abs(width) > 8 or max(map(abs, arm[3:])) > math.pi:
        raise ValueError("Action outside V6 range")
    r0 = rotation(snapshot["nominal_R"])
    r1 = rpy_to_matrix(np.asarray(matrix_to_rpy(r0)) + arm[3:]) if any(arm[3:]) else r0
    return {
        "position_m": wire.array(snapshot["nominal_m"], (3,)) + np.asarray(arm[:3]) / 100,
        "rotation_matrix": r1,
        "gripper_event": "close" if width < 0 else "open" if width > 0 else "hold",
        "rotation_tolerance_rad": np.asarray(bounds, dtype=np.float64),
    }


class Backend:
    def __init__(self, port):
        self.port = port

    def __call__(self, path, payload=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30 if path == "/action" else 3)
        try:
            body = None if payload is None else json.dumps(payload, allow_nan=False)
            conn.request("GET" if payload is None else "POST", path, body, {"Content-Type": "application/json"})
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(f"V6 backend status {response.status}")
            data = json.loads(response.read(1 << 20))
            if path in ("/health", "/action"):
                identity = json.loads(response.getheader("X-Franka-Model", '{"release":"offline"}'))
                data.update(identity)
            return data
        finally:
            conn.close()


class SparPolicy:
    def __init__(self, backend):
        self.backend = backend
        info = backend("/health")
        if not info.get("ready") or info.get("prompt_schema") != wire.SPAR_SCHEMA or not info.get("thinking"):
            raise ValueError("Expected a ready Panda nominal V6 backend")
        self.metadata = {
            "franka": wire.contract("spar"),
            "checkpoint_id": info["checkpoint_step"],
            "release": info.get("release", "offline"),
            "model_digest": info.get("model_digest"),
            "dataset_id": info.get("dataset_id"),
            "max_turns": 70,
            "max_model_len": info["max_model_len"],
        }
        self.session = None
        self.previous = None
        self.index = 0
        self.waypoint_id = None

    def infer(self, obs):
        if (
            "_ttc" in obs
            or obs["turn_index"] != self.index
            or self.index >= self.metadata["max_turns"]
            or obs["arrived_id"] != self.waypoint_id
            or not obs["anchor_id"]
        ):
            raise ValueError("Out of order waypoint or missing arrival acknowledgement")
        if self.session is None:
            self.session = uuid.uuid4().hex
        snapshot = obs["observation/reference"]
        req = {
            "episode_id": self.session,
            "turn_index": self.index,
            "state": state_for_model(snapshot),
            "mirror_instruction": False,
            "images": [base64.b64encode(im.tobytes()).decode("ascii") for im in wire.images(obs, (384, 512))],
        }
        if self.index == 0:
            req["task"] = obs["prompt"]
        else:
            req["prev_assistant_text"] = self.previous
        response = self.backend("/action", req)
        if (
            response["prompt_schema"] != wire.SPAR_SCHEMA
            or response["checkpoint_step"] != self.metadata["checkpoint_id"]
            or response.get("release", "offline") != self.metadata["release"]
            or response.get("model_digest") != self.metadata["model_digest"]
            or response["finish_reason"] != "stop"
        ):
            raise ValueError("Wrong or incomplete V6 generation")
        target = decode(response["text"], snapshot)
        self.previous = response["text"]
        self.waypoint_id = f"{self.session}-{self.index}"
        self.index += 1
        return {
            "waypoint": target,
            "waypoint_id": self.waypoint_id,
            "anchor_id": obs["anchor_id"],
            "turn_index": self.index - 1,
            "prompt_tokens": response.get("prompt_tokens"),
            "output_tokens": response.get("output_tokens"),
        }

    def reset(self):
        session, self.session = self.session, None
        self.previous = self.waypoint_id = None
        self.index = 0
        if session is not None:
            self.backend("/close", {"episode_id": session})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend-port", type=int, default=8102)
    parser.add_argument("--port", type=int, default=8002)
    args = parser.parse_args()
    wire.run(SparPolicy(Backend(args.backend_port)), args.port)


if __name__ == "__main__":
    main()
