"""Run with the Franka client's isolated test environment (see serving guide)."""

# ruff: noqa: E402, SLF001, FBT003  -- import sibling controller and exercise its internal planning boundary
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
from threading import Thread
import time
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
CLIENT = Path(os.getenv("FRANKA_CONTROL_ROOT", ROOT.parent / "franka_control"))
sys.path[:0] = [str(CLIENT / "src"), str(ROOT.parent / "spar"), str(ROOT / "packages/openpi-client/src")]
pytest.importorskip("data_collection.waypoint_executor")
from data_collection.policy_inference import ClosedLoopInference
from data_collection.policy_inference import InferenceSettings
from data_collection.waypoint_executor import Feedback
from spar.data_engine.robodesk import rpy_to_matrix
from utils.pose import rotvec_to_matrix

from examples.franka.real_server import SPAR_SCHEMA
from examples.franka.real_server import server
from examples.lawam_tasktol.serve_real import LaWAMPolicy
from examples.spar_tasktol.serve_real import SparPolicy
from examples.spar_tasktol.serve_real import decode


@contextmanager
def connected(policy, folder, **kwargs):
    with server(policy, 0) as service:
        thread = Thread(target=service.serve_forever, daemon=True)
        thread.start()
        model = policy.metadata["franka"]["model"]
        shape = (384, 512) if model == "spar" else (224, 224)

        def observe(settings):
            return {
                "prompt": settings.prompt,
                "observation/state": np.r_[np.zeros(6), 0.03, -0.03],
                "observation/image": np.full((*shape, 3), 10, np.uint8),
                "observation/wrist_image": np.full((*shape, 3), 80, np.uint8),
            }

        engine = ClosedLoopInference(observe, context=lambda: {"session_config": {"source": "mock"}})
        settings = InferenceSettings(
            policy_model=model,
            max_response_age_s=3.0,
            rollout_dir=str(folder),
            endpoint=f"ws://127.0.0.1:{service.socket.getsockname()[1]}",
            **kwargs,
        )
        engine.start(settings)
        try:
            yield engine
        finally:
            engine.cancel("test")
            assert engine.wait_for_archives()
            service.shutdown()
            thread.join(2)
            assert engine.status()["archive"]["state"] == "saved"


def test_lawam_physical_chunk(tmp_path):
    class Model:
        def predict_action(self, samples):
            (sample,) = samples
            assert sample["primary_image"][0].shape == (256, 256, 3)
            assert sample["state"].shape == (1, 7)
            assert sample["state"][0, 6] == pytest.approx(0.03)
            x = np.zeros((1, 8, 32), np.float32)
            x[0, :, 0] = 0.5
            x[0, :, 6] = -1
            return {"normalized_actions": x}

    policy = LaWAMPolicy(
        Model(), {"q01": [-0.02] * 7, "q99": [0.02] * 7}, dual=False, release="offline", checkpoint_id="fake"
    )
    with connected(policy, tmp_path, tolerance_mode="task") as engine:
        assert engine.pop_action() is None
        assert engine.wait_for_action(2), engine.status()
        action, gen, tol = engine.pop_action()
        assert engine.tolerance_mode == "task"
        assert tol is None
        np.testing.assert_allclose(action, [0.01, 0, 0, 0, 0, 0, -1], atol=1e-8)
        engine.submit(gen, action, lambda: SimpleNamespace(feasible=True))


def text_for(dx=6, width=0, dr=(0, 0, 0)):
    action = {
        "arm": {"x": dx, "y": 0, "z": 0, "roll": dr[0], "pitch": dr[1], "yaw": dr[2]},
        "gripper": {"width": width},
        "rotation_tolerance": {"rx": [0, 0.1], "ry": [0, 0.2], "rz": [0, 0.3]},
    }
    return "<think>\nmove\n</think>\n```json\n" + json.dumps(action) + "\n```"


class Endpoint:
    def __init__(self):
        self.calls = []
        self.closed = False

    def __call__(self, path, payload=None):
        if path == "/health":
            return {
                "ready": True,
                "prompt_schema": SPAR_SCHEMA,
                "thinking": True,
                "checkpoint_step": 600,
                "max_model_len": 65536,
            }
        if path == "/close":
            self.closed = True
            return {}
        assert path == "/action"
        self.calls.append(payload)
        return {"prompt_schema": SPAR_SCHEMA, "checkpoint_step": 600, "text": text_for(), "finish_reason": "stop"}


def test_live_sparse_client_waits_for_arrival(tmp_path):
    endpoint = Endpoint()
    with connected(SparPolicy(endpoint), tmp_path, tolerance_mode="model") as engine:
        p = np.zeros(3)
        start = time.monotonic()

        def sample(i):
            pose = np.eye(4)
            pose[:3, 3] = p
            return Feedback(
                np.r_[p, np.zeros(3), 0.04, -0.04], pose, np.eye(3), False, True, 0, start + i * 0.1, 0.015, 0.078
            )

        assert engine.pop_action(sample(0)) is None
        assert engine.wait_for_action(2), engine.status()
        assert endpoint.calls[0]["state"]["width_cm"] == 8
        for i in range(6):
            act, gen, tol = engine.pop_action(sample(i))
            np.testing.assert_allclose(tol, [0, 0.1, 0, 0.2, 0, 0.3])
            engine.submit(gen, act, lambda: SimpleNamespace(feasible=True))
            p += act[:3]
        np.testing.assert_allclose(p, [0.06, 0, 0])
        for i in range(6, 9):
            assert engine.pop_action(sample(i)) is None
            assert len(endpoint.calls) == 1
        assert engine.pop_action(sample(9)) is None
        assert engine.wait_for_action(2), engine.status()
        second = endpoint.calls[1]
        assert second["state"]["nominal_cm"] == [6, 0, 0]
        assert second["prev_assistant_text"] == text_for()
        assert second["turn_index"] == 1
        assert "task" not in second
        act, gen, _ = engine.pop_action(sample(10))
        engine.submit(gen, act, lambda: SimpleNamespace(feasible=False))
        assert engine.status()["phase"] == "error"
        assert engine.pop_action(sample(11)) is None
    for _ in range(100):
        if endpoint.closed:
            break
        time.sleep(0.005)
    assert endpoint.closed


@pytest.mark.parametrize(("width", "event"), [(-8, "close"), (8, "open"), (0, "hold")])
def test_nominal_noncommuting_rpy(width, event):
    rpy = np.array([2.9, 0.4, -3.13])
    r0 = rpy_to_matrix(rpy)
    delta = np.array([-0.04, 0.15, -0.1])
    snap = {"nominal_R": r0, "nominal_m": [0.2, 0.1, 0.15], "measured_R": np.eye(3)}
    wp = decode(text_for(3, width, delta.tolist()), snap)
    np.testing.assert_allclose(wp["position_m"], [0.23, 0.1, 0.15])
    np.testing.assert_allclose(wp["rotation_matrix"], rpy_to_matrix(rpy + delta))
    assert not np.allclose(wp["rotation_matrix"], rotvec_to_matrix(delta) @ r0)
    assert wp["gripper_event"] == event
    snap["nominal_R"] = rpy_to_matrix([0.3, np.pi / 2, -0.2])
    np.testing.assert_array_equal(decode(text_for(0), snap)["rotation_matrix"], snap["nominal_R"])


@pytest.mark.parametrize(
    "text",
    [
        text_for(float("nan")),
        text_for(width=9),
        text_for() + "extra",
        text_for().replace('"x": 6', '"x": 0, "x": 6'),
        text_for().replace("0.3", "-0.3"),
    ],
)
def test_malformed(text):
    with pytest.raises(ValueError, match="action|output|V6"):
        decode(text, {"nominal_R": np.eye(3), "nominal_m": np.zeros(3)})


def test_sparse_ipopt_closed_loop(tmp_path, monkeypatch):
    """Run the actual controller and solver. Only the sensor and actuator boundary is simulated."""
    from data_collection.key_control import KeyboardController
    from utils.pose import matrix_to_rotvec

    class SmallMove(Endpoint):
        def __call__(self, path, payload=None):
            result = super().__call__(path, payload)
            if path == "/action":
                result["text"] = text_for(0.3, dr=(0.003, 0.002, -0.002))
            return result

    kc = KeyboardController(no_robot=True, no_cameras=True, input_device="keyboard", planner_mode="ipopt")
    backend = SmallMove()
    q = kc.env.get_joint_positions().copy()
    kc.action_planner.reset(q)
    initial = kc.action_planner.nominal_pose.copy()
    monkeypatch.setattr(kc.env, "get_joint_positions", lambda: q.copy())
    monkeypatch.setattr(kc.env, "enqueue_joint_target", lambda target, **kw: np.copyto(q, target))
    monkeypatch.setattr(kc.env, "get_pending_action_count", lambda: 0)
    monkeypatch.setattr(kc.env, "get_camera_status", lambda: [{"ready": True}] * 2)
    monkeypatch.setattr(
        kc.env,
        "get_camera_frame_samples",
        lambda: ((np.full((480, 640, 3), 80, np.uint8),) * 2, [{"receive_monotonic_s": time.monotonic()}] * 2),
    )
    try:
        with connected(SparPolicy(backend), tmp_path, tolerance_mode="model") as engine:
            kc._inference = engine
            engine._observe = kc._inference_observation
            for _ in range(20):
                actual = kc.action_planner.accepted_rotation
                state = np.r_[kc.action_planner.nominal_pose[:3, 3], matrix_to_rotvec(actual), 0.04, -0.04]
                packet = kc._inference_input_action(np.zeros(7), (state, q))
                if packet is not None:
                    action, gen, tol = packet
                    result = engine.submit(
                        gen, action, lambda a=action, s=state, t=tol: kc._execute_inference_action(a, s, t)
                    )
                    assert result.feasible
                elif engine.status()["phase"] == "settling":
                    time.sleep(0.1)
                else:
                    assert engine.wait_for_action(2), engine.status()
                    if len(backend.calls) == 2:
                        break
            assert len(backend.calls) == 2
            assert engine.status()["submitted_steps"] == 3
            np.testing.assert_allclose(kc.action_planner.nominal_pose[:3, 3] - initial[:3, 3], [0.003, 0, 0], atol=1e-9)
    finally:
        kc.stop()


def test_replayed_request_does_not_append_a_turn():
    from openpi_client import msgpack_numpy
    from websockets.exceptions import ConnectionClosed
    from websockets.sync.client import connect

    endpoint = Endpoint()
    frame = np.ones((384, 512, 3), np.uint8)
    request = {
        "prompt": "pick",
        "observation/image": frame,
        "observation/wrist_image": frame,
        "episode_id": "session",
        "generation": 1,
        "request_id": 1,
        "obs_id": 1,
        "franka": {"version": 1, "execution": "nominal_waypoint"},
        "anchor_id": "sample",
        "turn_index": 0,
        "arrived_id": None,
        "observation/reference": {
            "closed_cmd": 0,
            "width_m": 0.08,
            "measured_m": [0.0] * 3,
            "measured_R": np.eye(3),
            "nominal_m": [0.0] * 3,
            "nominal_R": np.eye(3),
        },
    }
    with server(SparPolicy(endpoint), 0) as service:
        thread = Thread(target=service.serve_forever, daemon=True)
        thread.start()
        try:
            with connect(f"ws://127.0.0.1:{service.socket.getsockname()[1]}", compression=None) as ws:
                ws.recv(timeout=2)
                packet = msgpack_numpy.packb(request)
                ws.send(packet)
                response = ws.recv(timeout=2)
                ws.send(packet)
                assert ws.recv(timeout=2) == response
                request.update(turn_index=1, request_id=2, obs_id=2, anchor_id="later")
                ws.send(msgpack_numpy.packb(request))
                with pytest.raises(ConnectionClosed):
                    ws.recv(timeout=2)
                assert len(endpoint.calls) == 1
        finally:
            service.shutdown()
            thread.join(2)


def test_v6_hashes_and_worker_metadata(tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from examples.franka.release_hashes import spar_files
    from examples.spar_tasktol.backend import identify_worker
    from examples.spar_tasktol.backend import profile

    receipt = tmp_path / "merge_receipt.json"
    receipt.write_text("{}")
    assert profile(tmp_path) == {"release": "offline"}
    (tmp_path / "config.json").write_text("{}")
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"test fixture")
    receipt.write_text(
        json.dumps({"domain": "franka_real", "dataset_id": "fixture", "step": 600, "real_sha256": spar_files(tmp_path)})
    )
    identity = profile(tmp_path)
    app = FastAPI()

    @app.get("/health")
    @app.post("/action")
    async def healthy():
        return {"ready": True}

    identify_worker(app, identity)
    with TestClient(app) as client:
        for response in (client.get("/health"), client.post("/action")):
            assert response.json() == {"ready": True}
            assert json.loads(response.headers["X-Franka-Model"]) == identity
    weights.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Unverified"):
        profile(tmp_path)


def test_v6_reference_parity():
    import runpy

    from data_collection.waypoint_executor import cubic_schedule

    from examples.spar_tasktol.serve_real import state_for_model

    root = ROOT / "analysis/2026-12-24_spar_panda16_v6_tol800/runner/code"
    reference = runpy.run_path(str(root / "waypoint.py"))
    snapshot = Feedback(
        np.array([0.3, -0.21, 0.12345, 0.2, -0.04, 0.1, 0.03, -0.03]),
        np.eye(4),
        np.eye(3),
        True,
        True,
        0,
        0.0,
        0.015,
        np.pi / 40,
    ).reference()
    env = SimpleNamespace(
        _cached_raw={"fingers": [0.03, 0.03], "rotation": snapshot["measured_R"], "position": snapshot["measured_m"]},
        target=SimpleNamespace(position=snapshot["nominal_m"], rotation=snapshot["nominal_R"]),
        gripper_closed=True,
    )
    assert state_for_model(snapshot) == runpy.run_path(str(root / "panda_state.py"))["observation_state"](env)
    for distance, angle, gripper in [(0.06, 0, False), (0.05, 0.36, True), (0, 0.77, False)]:
        np.testing.assert_allclose(
            cubic_schedule(distance, angle, gripper, 0.015, np.pi / 40),
            reference["schedule"](distance, angle, 10 if gripper else 1),
        )
    action = {"x": 1.1, "y": 0, "z": 0, "roll": 0.3, "pitch": 0.2, "yaw": -0.12}
    pos, rotation = reference["decode_arm"](env.target.position, env.target.rotation, action)
    actual = decode(text_for(1.1, dr=(0.3, 0.2, -0.12)), snapshot)
    np.testing.assert_allclose(actual["position_m"], pos)
    np.testing.assert_allclose(actual["rotation_matrix"], rotation)


def test_v6_worker_http_history_and_reset(tmp_path, monkeypatch):
    """Run the pinned V6 ASGI service with a synthetic processor and generator."""
    import runpy
    import socket

    import uvicorn

    from examples.spar_tasktol.backend import identify_worker
    from examples.spar_tasktol.serve_real import Backend

    script = ROOT / "analysis/2026-12-24_spar_panda16_v6_tol800/runner/code/inference/serve_async.py"
    captured = []

    class Processor:
        image_processor = SimpleNamespace()

        @staticmethod
        def apply_chat_template(messages, **kwargs):
            from episode_format import GEN_PROMPT_THINK
            from episode_format import TURN_END
            from episode_format import _render_subsequent_user_turn

            prompt = messages[0]["content"] + GEN_PROMPT_THINK
            if len(messages) == 4:
                state = json.loads(messages[-1]["content"][0]["text"].splitlines()[0].removeprefix("State "))
                return prompt + "answer" + TURN_END + _render_subsequent_user_turn(state)
            return prompt

    class Generator:
        @staticmethod
        async def generate(prompt, params, **kwargs):
            captured.append(prompt)
            answer = SimpleNamespace(text=text_for(0.8).removeprefix("<think>\n"), finish_reason="stop", token_ids=[1])
            yield SimpleNamespace(prompt_token_ids=[1, 2], outputs=[answer])

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoProcessor=SimpleNamespace(from_pretrained=lambda *args, **kwargs: Processor())),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm",
        SimpleNamespace(
            AsyncEngineArgs=dict,
            SamplingParams=dict,
            AsyncLLMEngine=SimpleNamespace(from_engine_args=lambda *_: Generator()),
        ),
    )
    (tmp_path / "merge_receipt.json").write_text(json.dumps({"prompt_schema": SPAR_SCHEMA, "step": 600}))
    monkeypatch.setattr(
        sys, "argv", ["worker", "--port", "8102", "--model", str(tmp_path), "--mm-uuids", "--max-num-seqs", "1"]
    )
    monkeypatch.syspath_prepend(str(script.parent.parent))
    worker = runpy.run_path(str(script))
    app = worker["create_app"](worker["parse_args"]())
    identify_worker(app, {"release": "offline"})
    config = uvicorn.Config(app, log_level="error", ws="none", access_log=False)
    http = uvicorn.Server(config)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        thread = Thread(target=http.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            for _ in range(300):
                if http.started:
                    break
                time.sleep(0.01)
            assert http.started
            policy = SparPolicy(Backend(port))
            frame = np.full((384, 512, 3), 99, np.uint8)
            obs = {
                "prompt": "test",
                "observation/image": frame,
                "observation/wrist_image": frame,
                "anchor_id": "a",
                "turn_index": 0,
                "arrived_id": None,
                "observation/reference": {
                    "measured_m": [0] * 3,
                    "nominal_m": [0] * 3,
                    "nominal_R": np.eye(3),
                    "measured_R": np.eye(3),
                    "width_m": 0.08,
                    "closed_cmd": 0,
                },
            }
            first = policy.infer(obs)
            np.testing.assert_allclose(first["waypoint"]["position_m"], [0.008, 0, 0])
            policy.infer(dict(obs, turn_index=1, anchor_id="b", arrived_id=first["waypoint_id"]))
            assert [len(p["multi_modal_data"]["image"]) for p in captured] == [2, 4]
            assert captured[0]["multi_modal_uuids"]["image"] == captured[1]["multi_modal_uuids"]["image"][:2]
            assert "rotation_tolerance" in captured[1]["prompt"]
            policy.reset()
            assert policy.infer(obs)["waypoint_id"] != first["waypoint_id"]
            assert len(captured[2]["multi_modal_data"]["image"]) == 2
            policy.reset()
        finally:
            http.should_exit = True
            thread.join(3)


def test_dual_ttc_across_websocket(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    from examples.lawam_tasktol.test_policy import setup

    model, _ = setup(frozen=True)
    model.ttc_enabled = True
    policy = LaWAMPolicy(
        model.eval(), {"q01": [-0.01] * 7, "q99": [0.01] * 7}, dual=True, release="offline", checkpoint_id="cpu"
    )
    returned = []
    infer = policy.infer

    def trace(obs):
        result = infer(obs)
        returned.append((obs["_ttc"], result))
        return result

    policy.infer = trace
    with connected(policy, tmp_path, tolerance_mode="model", execution_steps=5, ttc_delay_steps=2) as engine:
        assert engine.pop_action() is None
        assert engine.wait_for_action(3), engine.status()
        for i in range(8):
            if i == 7:
                assert engine.wait_for_action(3), engine.status()
            action, gen, bounds = engine.pop_action()
            source, row = (0, i) if i < 7 else (1, 2)
            np.testing.assert_array_equal(action, returned[source][1]["actions"][row])
            np.testing.assert_array_equal(bounds, returned[source][1]["rotation_tolerance"][row])
            engine.submit(gen, action, lambda: SimpleNamespace(feasible=True))
        assert [item[0]["delay"] for item in returned] == [0, 2]
        for block in ("actions", "rotation_tolerance"):
            old = returned[0][1]["ttc"]["blocks"][block]
            np.testing.assert_array_equal(returned[1][0]["prefixes"][block][:2], old[5:7])
            np.testing.assert_array_equal(returned[1][1]["ttc"]["blocks"][block][:2], old[5:7])
