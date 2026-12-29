"""Compare the TTC numerics to the project's JAX implementation on CPU."""

import json

import jax.numpy as jnp
import numpy as np
import torch

from examples.lawam_tasktol import ttc
from examples.lawam_tasktol.dual_flow import normalize_bounds
from examples.lawam_tasktol.test_dual_flow import make
from examples.lawam_tasktol.test_dual_flow import targets
from openpi.models import rtc


def compare():
    cfg = rtc.TTCConfig(enabled=True)
    assert cfg.max_delay == ttc.protocol()["max_delay"]
    deltas = []
    for step in range(100):
        alpha = rtc.curriculum_alpha(step, 100, cfg)
        jax_p = np.asarray(rtc.delay_probabilities(alpha, cfg))
        torch_alpha, torch_p = ttc.schedule(step, 100)
        deltas.extend([abs(float(alpha) - torch_alpha), np.abs(jax_p - torch_p).max()])
    assert max(deltas) < 2e-7
    torch.manual_seed(222)
    delays, _ = ttc.training_delays(99, 100, torch.empty(100000))
    fractions = torch.bincount(delays, minlength=4) / len(delays)
    np.testing.assert_allclose(fractions.numpy(), cfg.target_delay_probabilities, atol=0.005)

    flow, dual, cond = make()
    action, mask, rad = targets()
    at = action[:, :8]
    tt = normalize_bounds(rad)
    delays = torch.tensor([1, 3])
    prefix = ttc.prefix_mask(delays, 2, "cpu")
    a_noise, t_noise = torch.randn_like(action), torch.randn_like(tt)
    tau = torch.tensor([0.375, 0.875])
    noises = iter([a_noise, t_noise])
    flow.sample_noise = lambda *_: next(noises)
    flow.sample_time = lambda *_: tau
    passed, predicted = [], []
    original = dual.velocity

    def spy(*args, **kw):
        passed.extend(args[2:4])
        velocity = original(*args, **kw)
        predicted.extend(velocity)
        return velocity

    dual.velocity = spy
    with torch.no_grad():
        losses = dual(flow, cond, action, mask, rad, delays=delays)
    errors = []
    for i, (x, z, width) in enumerate(((at, a_noise[:, :8], 7), (tt, t_noise, 6))):
        inputs, target, time, valid = rtc.flow_inputs(
            jnp.asarray(x.numpy()), jnp.asarray(z.numpy()), jnp.asarray(1 - tau.numpy()), jnp.asarray(delays.numpy())
        )
        assert np.array_equal(np.asarray(valid), (~prefix).numpy())
        np.testing.assert_allclose(time, 1 - torch.where(prefix, 1.0, tau[:, None]).numpy())
        error = float(np.abs(np.asarray(inputs) - passed[i].numpy()).max())
        assert error < 1e-6
        velocity = jnp.asarray(predicted[i].numpy())
        loss = rtc.mask_loss(jnp.mean((velocity + target)[..., :width] ** 2, axis=-1), valid).mean()
        diff = abs(float(loss) - losses[i].item())
        assert diff < 1e-5
        errors.append({"input_max_abs": error, "loss_abs": diff})

    return {
        "seed": 222,
        "schedule_max_abs": float(max(deltas)),
        "delay_fractions_100k": fractions.tolist(),
        "action": errors[0],
        "rotation_tolerance": errors[1],
    }


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))
