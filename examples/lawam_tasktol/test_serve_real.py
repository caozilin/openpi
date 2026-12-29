import numpy as np
import pytest

from .serve_real import LaWAMPolicy
from .test_policy import setup
from .ttc import protocol


@pytest.mark.parametrize("delay", [0, 2, 3])
def test_cpu_dual_token_serving(delay):
    model, _ = setup(frozen=True)
    model.ttc_enabled = True
    stats = {"q01": [-0.01] * 7, "q99": [0.01] * 7}
    service = LaWAMPolicy(model.eval(), stats, dual=True, release="offline", checkpoint_id="cpu-test")
    frame = np.ones((224, 224, 3), np.uint8)
    obs = {
        "prompt": "move",
        "observation/image": frame,
        "observation/wrist_image": frame,
        "observation/state": np.array([0.0] * 6 + [0.04]),
        "_ttc": {"version": 1, "space": "model_normalized", "delay": 0, "prefixes": {}},
    }
    assert service.metadata["ttc"] == protocol()
    first = service.infer(obs)
    prefixes = {k: np.zeros_like(v) for k, v in first["ttc"]["blocks"].items()}
    for name, prefix in prefixes.items():
        prefix[:delay] = first["ttc"]["blocks"][name][5 : 5 + delay]
    obs["_ttc"].update(prefixes=prefixes, delay=delay)
    second = service.infer(obs)
    assert np.max(np.abs(second["actions"][:, :6])) <= 0.010001
    for name, prefix in prefixes.items():
        np.testing.assert_array_equal(second["ttc"]["blocks"][name][:delay], prefix[:delay])
        np.testing.assert_array_equal(second[name][:delay], first[name][5 : 5 + delay])
