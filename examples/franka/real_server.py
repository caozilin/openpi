"""OpenPI-compatible transport. One connection owns one robot episode."""

from __future__ import annotations

import hashlib
import logging
import threading
import time

import numpy as np
from openpi_client import msgpack_numpy
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve

SPAR_SCHEMA = "panda16_spar_nominal_delta_v6_cubic_tol"
IMAGES = ("observation/image", "observation/wrist_image")


def contract(model, *, tolerance=True):
    if model not in ("spar", "lawam"):
        raise ValueError("Unknown policy")
    common = {
        "version": 1,
        "model": model,
        "frame": "panda_base",
        "control_hz": 10,
        "tolerance": "phase_bounds6_rad" if tolerance else "none",
    }
    if model == "spar":
        return dict(
            common,
            execution="nominal_waypoint",
            motion="absolute_nominal_m_R33",
            observation="panda512x384_rgb_measured_nominal",
            gripper="open_close_hold",
            prompt_schema=SPAR_SCHEMA,
        )
    return dict(
        common,
        execution="delta_chunk",
        motion="delta_m_left_rotvec_rad",
        observation="real224_rgb_state7",
        gripper="positive_close_else_open",
        horizon=8,
    )


def array(value, shape):
    x = np.asarray(value)
    if x.dtype.kind not in "iuf" or x.shape != shape or not np.isfinite(x).all():
        raise ValueError(f"Invalid numeric field, expected {shape}")
    return x.astype(np.float64)


def images(obs, shape):
    for name in IMAGES:
        im = obs[name]
        if not isinstance(im, np.ndarray) or im.dtype != np.uint8 or im.shape != (*shape, 3) or not im.any():
            raise ValueError(f"Invalid {name}")
        yield im


def validate_request(obs, metadata):
    info = metadata["franka"]
    expected = {"version": 1, "execution": info["execution"]}
    if obs.get("franka") != expected:
        raise ValueError("Missing or wrong Franka execution contract")
    if not isinstance(obs["prompt"], str) or not obs["prompt"].strip() or len(obs["prompt"]) > 2000:
        raise ValueError("Missing instruction")
    if not isinstance(obs["episode_id"], str) or not 1 <= len(obs["episode_id"]) <= 64:
        raise ValueError("Invalid episode")
    for key in ("generation", "request_id", "obs_id"):
        if type(obs[key]) is not int or obs[key] < 0:
            raise ValueError("Invalid sequence")
    return {k: obs[k] for k in ("episode_id", "generation", "request_id", "obs_id")}


class Handler:
    """Serialize access to a stateful model, including teardown on disconnect."""

    def __init__(self, policy):
        self.policy = policy
        self.owner = threading.Lock()

    def __call__(self, ws):
        if not self.owner.acquire(blocking=False):
            ws.close(1013, "policy busy")
            return
        try:
            ws.send(msgpack_numpy.packb(self.policy.metadata))
            identity, previous, reply = None, None, None
            expected = 1
            while True:
                packet = ws.recv(timeout=120)
                if not isinstance(packet, bytes):
                    raise ValueError("Expected MessagePack")
                digest = hashlib.sha256(packet).digest()
                if digest == previous:
                    ws.send(reply)
                    continue
                obs = msgpack_numpy.unpackb(packet)
                ids = validate_request(obs, self.policy.metadata)
                key = (ids["episode_id"], ids["generation"], obs["prompt"])
                if (
                    (identity is not None and key != identity)
                    or ids["request_id"] != expected
                    or ids["obs_id"] != expected
                ):
                    raise ValueError("Wrong session or out-of-order request")
                identity = key
                started = time.monotonic()
                result = self.policy.infer(obs)
                result.update(ids, server_timing={"infer_ms": (time.monotonic() - started) * 1000})
                reply = msgpack_numpy.packb(result)
                ws.send(reply)
                previous = digest
                expected += 1
        except ConnectionClosed:
            pass
        except Exception as error:
            # Do not send model output, prompts, paths or stack traces to the controller.
            logging.warning("Inference rejected (%s)", type(error).__name__)
            ws.close(1011, f"inference rejected ({type(error).__name__})")
        finally:
            try:
                self.policy.reset()
            finally:
                self.owner.release()


def server(policy, port):
    return serve(Handler(policy), "127.0.0.1", port, compression=None, max_size=2**21, close_timeout=2)


def run(policy, port):
    with server(policy, port) as service:
        print(f"Serving {policy.metadata['franka']['model']} on ws://127.0.0.1:{port}", flush=True)
        service.serve_forever()
