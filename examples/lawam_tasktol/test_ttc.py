"""Exercise LaWAM's real DiT layers and OpenPI's unmodified TTC client on CPU."""

import numpy as np
import pytest
import torch

from . import policy
from . import ttc
from .dual_flow import LIMIT
from .dual_flow import H
from .dual_flow import normalize_bounds
from .test_dual_flow import make
from .test_dual_flow import targets
from .test_policy import setup
from .train import save


def test_schedule_and_mask():
    assert ttc.schedule(20, 100) == (0, (1.0, 0.0, 0.0, 0.0))
    assert ttc.schedule(40, 100)[1] == pytest.approx((0.55, 0.025, 0.4, 0.025))
    assert ttc.schedule(60, 100) == (1, ttc.TARGET)
    d = torch.tensor([0, 1, 2, 3])
    known = ttc.prefix_mask(d, 4, "cpu")
    error = torch.arange(4 * H, dtype=torch.float32).reshape(4, H, 1).requires_grad_()
    a, t = ttc.suffix_losses(error.expand(-1, -1, 7), (2 * error).expand(-1, -1, 6), known)
    expected = error[~known].square().mean()
    torch.testing.assert_close(a, expected)
    torch.testing.assert_close(t, 4 * expected)
    (a + t).backward()
    assert not error.grad[known].any()
    with pytest.raises(ValueError, match="delay"):
        ttc.prefix_mask(torch.tensor([4]), 1, "cpu")


def test_zero_delay_and_mixed_training(monkeypatch):
    flow, dual, cond = make()
    a, mask, rad = targets()
    torch.manual_seed(7)
    baseline = dual(flow, cond, a, mask, rad)
    torch.manual_seed(7)
    zero = dual(flow, cond, a, mask, rad, delays=torch.zeros(2, dtype=torch.long))
    torch.testing.assert_close(zero, baseline)
    seen = {}
    original = dual.velocity

    def spy(*args, **kwargs):
        seen["a"], seen["t"] = args[2:4]
        return original(*args, **kwargs)

    monkeypatch.setattr(dual, "velocity", spy)
    delays = torch.tensor([0, 3])
    act, tol = dual(flow, cond, a, mask, rad, delays=delays)
    assert torch.equal(seen["a"][1, :3], a[1, :3])
    assert torch.equal(seen["t"][1, :3], normalize_bounds(rad)[1, :3])
    assert not torch.equal(seen["a"][0, :3], a[0, :3])
    (act + tol).backward()
    assert any(p.grad is not None and p.grad.abs().max() > 0 for p in flow.DiT.parameters())
    assert all(p.grad is not None and p.grad.isfinite().all() for p in dual.parameters())


@pytest.mark.parametrize(("alt", "future"), [(True, 2), (False, 0)])
def test_each_euler_step_and_cfg(alt, future):
    flow, dual, cond = make(alternate=alt, prefix=future)
    a = torch.randn(2, H, 7)
    t = torch.randn(2, H, 6)
    delay = torch.tensor([1, 3])
    known = ttc.prefix_mask(delay, 2, "cpu")
    prior = ttc.Prior(a, t, delay)
    times, ac, tc = [], [], []
    flow.DiT.register_forward_pre_hook(lambda _, __, kw: times.append(kw["timestep"]), with_kwargs=True)
    flow.action_encoder.register_forward_pre_hook(lambda _, args: ac.append(args[0]))
    dual.tol_encoder.register_forward_pre_hook(lambda _, args: tc.append(args[0]))
    torch.manual_seed(21)
    out_a, out_t = dual.sample(flow, cond, prior=prior, guidance=1.5, steps=4, model_space=True)
    assert len(times) == 8
    assert len(ac) == len(tc) == 4
    for buckets in times:
        assert buckets.shape == (2, future + 2 * H)
        aa, tt = buckets[:, future:].chunk(2, dim=1)
        assert torch.equal(aa, tt)
        assert (aa[known] == flow.config.num_timestep_buckets - 1).all()
    for x, y in zip(ac, tc, strict=True):
        assert torch.equal(x[..., :7][known], a[known])
        assert not x[..., 7:][known].any()
        assert torch.equal(y[known], t[known])
    assert torch.equal(out_a[known], a[known])
    assert torch.equal(out_t[known], t[known])
    torch.manual_seed(21)
    changed_t = dual.sample(flow, cond, prior=ttc.Prior(a, t + 3, delay), guidance=1.5, steps=4, model_space=True)
    assert torch.equal(changed_t[0], out_a)
    assert not torch.equal(changed_t[1][~known], out_t[~known])
    torch.manual_seed(21)
    changed_a = dual.sample(flow, cond, prior=ttc.Prior(a + 1, t, delay), guidance=1.5, steps=4, model_space=True)
    assert not torch.equal(changed_a[0][~known], out_a[~known])


def test_request_contract_and_recovery(tmp_path, monkeypatch):
    p, batch = setup(frozen=False)
    request = {"version": 1, "space": "model_normalized", "delay": 0, "prefixes": {}}
    with pytest.raises(ValueError, match="checkpoint"):
        p.eval().infer({"_ttc": request})
    p.ttc_enabled = True
    with pytest.raises(ValueError, match="training step"):
        p.train()(batch)
    losses = p(batch, training_step=70, total_training_steps=100)
    assert sum(losses[f"ttc/delay_{i}_fraction"] for i in range(4)) == 1
    losses["total_loss"].backward()
    for step in (10, 71):
        save(p, p, tmp_path, step, None, 0, 1, total_steps=100)

    def restore(path):
        loaded, _ = setup(frozen=True)
        policy.restore_parameters(loaded.base, path)
        return loaded

    monkeypatch.setattr(policy, "build_model", restore)
    assert not policy.load_policy(tmp_path / "step_00010").get_server_metadata()
    q = policy.load_policy(tmp_path / "step_00071")
    assert q.get_server_metadata()["ttc"]["blocks"] == {"actions": 7, "rotation_tolerance": 6}
    torch.manual_seed(55)
    old = q.infer({})
    torch.manual_seed(55)
    new = q.infer({"_ttc": request})
    for key in old:
        np.testing.assert_array_equal(old[key], new[key])
    priors = new["ttc"]["blocks"]
    for d in (1, 2, 3):
        reply = q.infer({"_ttc": dict(request, delay=d, prefixes=priors)})
        for name in priors:
            np.testing.assert_array_equal(reply["ttc"]["blocks"][name][:d], priors[name][:d])
    assert np.max(reply["rotation_tolerance"]) <= LIMIT + 1e-6
    for bad in ({"delay": 4}, {"delay": 2}, {"space": "rad"}, {"prefixes": {"actions": priors["actions"]}}):
        with pytest.raises(ValueError, match="TTC"):
            q.infer({"_ttc": dict(request, **bad)})


@pytest.mark.parametrize("delay", [0, 2, 3])
def test_real_pi05_client(delay, monkeypatch):
    from openpi_client.ttc_action_chunk_broker import TTCActionChunkBroker

    p, _ = setup(frozen=False)
    p.ttc_enabled = True
    p.eval()
    results, delays = [], []
    original = p.infer

    def record(obs):
        delays.append(obs["_ttc"]["delay"])
        result = original(obs)
        results.append(result)
        return result

    monkeypatch.setattr(p, "infer", record)
    broker = TTCActionChunkBroker(p, replan_steps=5, delay_steps=delay)
    try:
        rows = [broker.infer({}) for _ in range(14)]
        assert delays == [0, delay, delay]
        for i, row in enumerate(rows):
            chunk = max(0, (i - delay) // 5)
            assert set(row) == set(ttc.BLOCKS)
            for key in row:
                np.testing.assert_array_equal(row[key], results[chunk][key][i - chunk * 5])
        broker.reset()
        broker.infer({})
        assert delays[-1] == 0
    finally:
        broker.close()
