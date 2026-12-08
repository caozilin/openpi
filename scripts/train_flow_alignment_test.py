import dataclasses
import types

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from openpi.models import model as model_lib
from openpi.models import pi0
from openpi.models import rtc
from openpi.training import config
from openpi.training import data_loader
from openpi.training import sharding
from openpi.training import utils
from scripts import train


@pytest.mark.parametrize("devices", [1, 4, 8])
def test_sampler_and_paired_rows_are_local_to_each_shard(devices):
    if len(jax.devices()) < devices:
        pytest.skip("Not enough JAX CPU devices")
    unpaired = np.arange(64)
    pairs = np.column_stack((np.arange(64, 80), np.arange(80, 96)))
    sampler = data_loader._FlowAlignmentBatchSampler(unpaired, pairs, 80, shuffle=True, seed=42)
    items = [({"row": nominal, "actions": 0}, None if tol is None else {"row": tol, "actions": 0})
             for nominal, tol in next(iter(sampler))]
    nominal, tolerance = data_loader._collate_flow_alignment(items)
    assert nominal["row"].shape == (80,)
    assert set(nominal["row"]) == set(range(80))
    assert set(tolerance) == {"row"}
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:devices]).reshape(devices, 1), sharding.DATA_AXIS)
    layout = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    with sharding.set_mesh(mesh):
        selected = jax.jit(pi0._paired_rows, in_shardings=layout, out_shardings=layout)(
            jax.device_put(nominal["row"], layout)
        )
    np.testing.assert_array_equal(selected + 16, tolerance["row"])
    for shard in selected.addressable_shards:
        assert shard.data.shape == (16 // devices,)


def test_both_branches_share_conditions_and_only_tolerance_gets_consistency_gradient(monkeypatch):
    monkeypatch.setattr(model_lib, "preprocess_observation", lambda _rng, obs, **_kwargs: obs)
    monkeypatch.setattr(rtc, "sample_delays", lambda _rng, shape, _probabilities: jnp.arange(shape[0]) % 3)
    plan = config.get_config("pi05_panda_1204_tolerance_flow_alignment")
    actions = jnp.arange(80 * 4 * 32, dtype=jnp.float32).reshape(80, 4, 32) / 1000
    fake = types.SimpleNamespace(
        pi05=True, ttc=plan.model.ttc, action_loss_groups=plan.model.action_loss_groups,
        _sample_flow=lambda rng, shape: (rng, jnp.zeros(shape), jnp.linspace(0.1, 0.9, shape[0])),
        _flow_velocity=lambda obs, noisy, time: noisy + time[..., None] + obs.state[:, None, None],
    )

    def objective(nominal_state, tolerance_state):
        (fm, consistency), _ = pi0.Pi0.compute_tolerance_flow_alignment(
            fake, jax.random.key(0), types.SimpleNamespace(state=nominal_state), actions,
            types.SimpleNamespace(state=tolerance_state), training_step=7000, total_training_steps=15000,
        )
        return consistency, fm

    nominal = jnp.zeros(80)
    tolerance = jnp.arange(1, 17, dtype=jnp.float32)
    (consistency, fm), (nominal_grad, tolerance_grad) = jax.jit(
        jax.value_and_grad(objective, argnums=(0, 1), has_aux=True)
    )(nominal, tolerance)
    np.testing.assert_allclose(consistency, 1.5 * jnp.mean(tolerance**2), rtol=1e-6)
    np.testing.assert_array_equal(nominal_grad, 0)
    np.testing.assert_allclose(tolerance_grad, 3.0 * tolerance / 16, rtol=1e-6)
    np.testing.assert_array_equal(objective(nominal, tolerance + 3)[1], fm)
    assert plan.model.action_loss_groups == (("action", 0, 7, 1.0), ("rotation_tolerance", 7, 13, 0.5))
    assert plan.model.ttc.enabled
    assert plan.fsdp_devices == 1
    assert plan.num_train_steps == 15_000


class MiniAlignmentModel(nnx.Module):
    def __init__(self):
        self.parameter = nnx.Param(jnp.asarray(2.0))
        self.frozen = nnx.Param(jnp.asarray(3.0))

    def compute_tolerance_flow_alignment(self, *_args, **_kwargs):
        value = self.parameter.value
        return (value**2, self.frozen.value * value), {}


def test_joint_gradient_and_unweighted_swanlab_norms():
    plan = dataclasses.replace(config.get_config("pi05_panda_1204_tolerance_flow_alignment"), log_interval=10)
    model_def, trainable, frozen = nnx.split(MiniAlignmentModel(), nnx.PathContains("parameter"), ...)
    step = jax.jit(lambda current: train.flow_alignment_gradients(
        plan, model_def, frozen, trainable, jax.random.key(0), current, (None, None, None),
    ))
    for completed, weight, should_log in [(2000, 0.0, True), (2500, 0.5, True), (2501, 0.501, False),
                                         (3000, 1.0, True), (15000, 1.0, True)]:
        loss, info, grads = step(jnp.asarray(completed - 1))
        assert float(loss) == pytest.approx(4.0 + weight * 6.0)
        assert float(grads.parameter.value) == pytest.approx(4.0 + weight * 3.0)
        assert float(info["alignment/lambda"]) == pytest.approx(weight)
        assert float(info["grad_norm/fm"]) == (4.0 if should_log else 0.0)
        assert float(info["grad_norm/consistency"]) == (3.0 if should_log else 0.0)


def test_real_train_step_updates_once_and_keeps_frozen_parameters():
    plan = dataclasses.replace(
        config.get_config("pi05_panda_1204_tolerance_flow_alignment"), freeze_filter=nnx.PathContains("frozen"),
    )
    model_def, params = nnx.split(MiniAlignmentModel())
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.sgd(0.1))
    state = utils.TrainState(
        step=jnp.asarray(2999),
        params=params,
        model_def=model_def,
        opt_state=optimizer.init(params.filter(plan.trainable_filter)),
        tx=optimizer,
        ema_decay=None,
    )
    batch = (plan.model.fake_obs(5), plan.model.fake_act(5), plan.model.fake_obs(1))
    updated, metrics = jax.jit(lambda current: train.train_step(plan, jax.random.key(0), current, batch))(state)
    assert int(updated.step) == 3000
    assert float(updated.params.parameter.value) == pytest.approx(1.9)
    assert float(updated.params.frozen.value) == 3.0
    assert float(metrics["grad_norm"]) == 7.0


def test_ttc_averages_samples_equally_even_with_different_valid_lengths():
    loss = jnp.asarray([[1.0, 1.0, 1.0], [99.0, 99.0, 3.0]])
    valid = jnp.asarray([[True, True, True], [False, False, True]])
    assert float(pi0._mean_valid_per_sample(loss, valid)) == 2.0
