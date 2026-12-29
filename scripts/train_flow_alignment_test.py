import dataclasses
import functools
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


@pytest.mark.parametrize("devices", [1, 4, 7])
def test_sampler_and_paired_rows_are_local_to_each_shard(devices):
    if len(jax.devices()) < devices:
        pytest.skip("Not enough JAX CPU devices")
    batch_size = 84 if devices == 7 else 72
    pair_count = batch_size // 6
    nominal_count = pair_count * 5
    unpaired = np.arange(pair_count * 4)
    pairs = np.column_stack((np.arange(len(unpaired), nominal_count), np.arange(nominal_count, batch_size)))
    sampler = data_loader._FlowAlignmentBatchSampler(
        unpaired, pairs, batch_size, shuffle=True, seed=42, start_step=1000,
    )
    items = [({"row": nominal, "actions": 0}, None if tol is None else {"row": tol, "actions": 0})
             for nominal, tol in next(iter(sampler))]
    nominal, tolerance = data_loader._collate_flow_alignment(items)
    assert nominal["row"].shape == (nominal_count,)
    assert set(nominal["row"]) == set(range(nominal_count))
    assert set(tolerance) == {"row"}
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:devices]).reshape(devices, 1), sharding.DATA_AXIS)
    layout = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    with sharding.set_mesh(mesh):
        nominal_rows = jax.device_put(nominal["row"], layout)
        tolerance_rows = jax.device_put(tolerance["row"], layout)
        packed = jax.jit(pi0._pack_alignment_rows, in_shardings=(layout, layout), out_shardings=layout)(
            nominal_rows, tolerance_rows,
        )
        unpacked_nominal, unpacked_tolerance = jax.jit(
            pi0._unpack_alignment_rows, in_shardings=layout, out_shardings=(layout, layout),
        )(packed)
        selected = jax.jit(pi0._paired_rows, in_shardings=layout, out_shardings=layout)(
            unpacked_nominal
        )
    np.testing.assert_array_equal(unpacked_nominal, nominal_rows)
    np.testing.assert_array_equal(unpacked_tolerance, tolerance_rows)
    np.testing.assert_array_equal(selected + pair_count, tolerance["row"])
    for shard in selected.addressable_shards:
        assert shard.data.shape == (pair_count // devices,)
    for shard in packed.addressable_shards:
        assert shard.data.shape == (batch_size // devices,)


def test_libero_alignment_recipe():
    plan = config.get_config("pi05_libero_tolerance_flow_alignment_7gpu")
    assert isinstance(plan.data, config.LeRobotLiberoJointDataConfig)
    assert plan.data.tolerance_trajectory_action_loss_weight == 1
    assert plan.tolerance_flow_alignment and plan.model.ttc.enabled and plan.model.tolerance_tokens
    assert (plan.batch_size, plan.expected_device_count, plan.fsdp_devices) == (84, 7, 1)
    assert (plan.num_train_steps, plan.save_interval, plan.keep_period) == (15_000, 3_000, 3_000)


def test_panda_single_gpu_recipe_changes_only_device_and_batch():
    baseline = config.get_config("pi05_panda_1204_tolerance_flow_alignment")
    single = config.get_config("pi05_panda_1204_tolerance_flow_alignment_1gpu")
    assert (single.expected_device_count, single.batch_size, single.fsdp_devices, single.alignment_microbatches) == (
        1, 18, 1, 1,
    )
    assert dataclasses.replace(
        single,
        name=baseline.name,
        exp_name=baseline.exp_name,
        expected_device_count=baseline.expected_device_count,
        batch_size=baseline.batch_size,
    ) == baseline


def test_warmup_skips_replay_reads_even_across_sampler_epochs():
    unpaired = np.arange(48)
    pairs = np.column_stack((np.arange(48, 60), np.arange(60, 72)))
    sampler = data_loader._FlowAlignmentBatchSampler(unpaired, pairs, 72, shuffle=False, seed=42, start_step=999)
    reads = []

    class Dataset:
        def __getitem__(self, index):
            reads.append(index)
            return {"actions": index}

    dataset = data_loader._FlowAlignmentDataset(Dataset())
    _, warmup = data_loader._collate_flow_alignment([dataset[index] for index in next(iter(sampler))])
    assert warmup is None
    assert reads == list(np.column_stack((unpaired.reshape(-1, 4), pairs[:, 0])).ravel())
    reads.clear()
    _, active = data_loader._collate_flow_alignment([dataset[index] for index in next(iter(sampler))])
    assert active is not None
    assert [row for row in reads if row >= 60] == list(range(60, 72))


def test_both_branches_share_conditions_and_only_tolerance_gets_consistency_gradient(monkeypatch):
    monkeypatch.setattr(model_lib, "preprocess_observation", lambda _rng, obs, **_kwargs: obs)
    monkeypatch.setattr(rtc, "sample_delays", lambda _rng, shape, _probabilities: jnp.arange(shape[0]) % 3)
    plan = config.get_config("pi05_panda_1204_tolerance_flow_alignment")
    actions = jnp.arange(60 * 4 * 32, dtype=jnp.float32).reshape(60, 4, 32) / 1000
    forward_sizes = []

    def velocity(obs, noisy, time):
        forward_sizes.append(obs.state.shape[0])
        return noisy + time[..., None] + obs.state[:, 0, None, None]

    fake = types.SimpleNamespace(
        pi05=True, ttc=plan.model.ttc, action_loss_groups=plan.model.action_loss_groups,
        training_image_keys=model_lib.IMAGE_KEYS,
        _sample_flow=lambda rng, shape: (rng, jnp.zeros(shape), jnp.linspace(0.1, 0.9, shape[0])),
        _flow_velocity=velocity,
    )

    def observation(state):
        return model_lib.Observation(images={}, image_masks={}, state=state[:, None])

    def objective(nominal_state, tolerance_state):
        (fm, consistency), _ = pi0.Pi0.compute_tolerance_flow_alignment(
            fake, jax.random.key(0), observation(nominal_state), actions,
            observation(tolerance_state), training_step=7000, total_training_steps=15000,
        )
        return consistency, fm

    nominal = jnp.zeros(60)
    tolerance = jnp.arange(1, 13, dtype=jnp.float32)
    (consistency, fm), (nominal_grad, tolerance_grad) = jax.jit(
        jax.value_and_grad(objective, argnums=(0, 1), has_aux=True)
    )(nominal, tolerance)
    np.testing.assert_allclose(consistency, 1.5 * jnp.mean(tolerance**2), rtol=1e-6)
    np.testing.assert_array_equal(nominal_grad, 0)
    np.testing.assert_allclose(tolerance_grad, 3.0 * tolerance / 12, rtol=1e-6)
    assert forward_sizes == [72]
    np.testing.assert_allclose(objective(nominal, tolerance + 3)[1], fm, rtol=1e-6)
    forward_sizes.clear()
    (warmup_fm, warmup_consistency), _ = pi0.Pi0.compute_tolerance_flow_alignment(
        fake, jax.random.key(0), observation(nominal), actions, None, training_step=7000, total_training_steps=15000,
    )
    assert forward_sizes == [60]
    assert warmup_consistency is None
    np.testing.assert_allclose(warmup_fm, fm, rtol=1e-6)
    assert plan.model.action_loss_groups == (("action", 0, 7, 1.0), ("rotation_tolerance", 7, 13, 0.5))
    assert plan.model.ttc.enabled
    assert plan.fsdp_devices == 1
    assert plan.batch_size == 72
    assert plan.expected_device_count == 4
    assert plan.num_train_steps == 15_000


class MiniAlignmentModel(model_lib.BaseModel):
    def __init__(self):
        self.parameter = nnx.Param(jnp.asarray(2.0))
        self.frozen = nnx.Param(jnp.asarray(3.0))

    def compute_tolerance_flow_alignment(self, rng, nominal, actions, tolerance, **_kwargs):
        value = self.parameter.value
        return (value**2, None if tolerance is None else self.frozen.value * value), {}

    def compute_loss_with_breakdown(self, rng, nominal, actions, **kwargs):
        assert kwargs["train"] and "training_step" in kwargs
        return self.compute_loss(rng, nominal, actions, train=True), {}

    def compute_loss(self, rng, nominal, actions, *, train=False):
        return jnp.broadcast_to(self.parameter.value**2, actions.shape[:2])

    def sample_actions(self, rng, observation, **kwargs):
        raise NotImplementedError


def test_joint_gradient_and_unweighted_swanlab_norms():
    plan = dataclasses.replace(config.get_config("pi05_panda_1204_tolerance_flow_alignment"), log_interval=10)
    model_def, trainable, frozen = nnx.split(MiniAlignmentModel(), nnx.PathContains("parameter"), ...)
    step = jax.jit(lambda current, tolerance, should_log: train.flow_alignment_gradients(
        plan, model_def, frozen, trainable, jax.random.key(0), current, (None, None, tolerance),
        log_gradients=should_log,
    ), static_argnames=("should_log",))
    for completed, active, should_log in [
        (1000, False, True), (1001, True, False), (1010, True, True),
    ]:
        loss, info, grads = step(jnp.asarray(completed - 1), jnp.ones(1) if active else None, should_log)
        assert float(loss) == pytest.approx(10.0 if active else 4.0)
        assert float(grads.parameter.value) == pytest.approx(7.0 if active else 4.0)
        assert float(info["alignment/lambda"]) == float(active)
        assert ("loss/consistency" in info) == active
        assert info.get("grad_norm/fm") == (4.0 if should_log else None)
        assert info.get("grad_norm/consistency") == (3.0 if active and should_log else None)


def test_real_train_step_updates_once_and_keeps_frozen_parameters():
    plan = dataclasses.replace(
        config.get_config("pi05_panda_1204_tolerance_flow_alignment"), freeze_filter=nnx.PathContains("frozen"),
    )
    model_def, params = nnx.split(MiniAlignmentModel())
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.sgd(0.1))
    state = utils.TrainState(
        step=jnp.asarray(999),
        params=params,
        model_def=model_def,
        opt_state=optimizer.init(params.filter(plan.trainable_filter)),
        tx=optimizer,
        ema_decay=None,
    )
    devices = min(4, len(jax.devices()))
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:devices]).reshape(devices, 1), sharding.DATA_AXIS)
    layout = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replica = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    def compile_step(*, log_gradients):
        return jax.jit(
            functools.partial(train.train_step, plan, log_alignment_gradients=log_gradients),
            in_shardings=(replica, replica, layout),
            out_shardings=(replica, replica),
        )

    log_step = compile_step(log_gradients=True)
    step = compile_step(log_gradients=False)
    nominal, actions, tolerance = jax.device_put(
        (plan.model.fake_obs(60), plan.model.fake_act(60), plan.model.fake_obs(12)), layout,
    )
    rng = jax.device_put(jax.random.key(0), replica)
    warmed, warmup_metrics = log_step(rng, state, (nominal, actions, None))
    ordinary = dataclasses.replace(plan, tolerance_flow_alignment=False)
    ordinary_warmed, ordinary_metrics = jax.jit(functools.partial(train.train_step, ordinary))(
        rng, state, (nominal, actions),
    )
    assert int(warmed.step) == 1000
    assert float(warmed.params.parameter.value) == float(ordinary_warmed.params.parameter.value)
    assert float(warmup_metrics["loss/fm"]) == float(ordinary_metrics["loss"])
    assert float(warmup_metrics["alignment/lambda"]) == 0.0
    assert float(warmup_metrics["grad_norm/fm"]) == 4.0
    assert "grad_norm/consistency" not in warmup_metrics
    updated, metrics = step(rng, warmed, (nominal, actions, tolerance))
    assert int(updated.step) == 1001
    assert float(updated.params.parameter.value) == pytest.approx(1.8)
    assert float(updated.params.frozen.value) == 3.0
    assert float(metrics["grad_norm"]) == pytest.approx(6.8)


def test_ttc_averages_samples_equally_even_with_different_valid_lengths():
    loss = jnp.asarray([[1.0, 1.0, 1.0], [99.0, 99.0, 3.0]])
    valid = jnp.asarray([[True, True, True], [False, False, True]])
    assert float(pi0._mean_valid_per_sample(loss, valid)) == 2.0


def test_microbatch_split_and_exact_accumulated_norms():
    nominal, actions, replay = jax.jit(lambda batch: train.alignment_microbatches(batch, 4, 3))(
        (jnp.arange(60), jnp.arange(60), jnp.arange(12))
    )[1]
    np.testing.assert_array_equal(nominal[4::5], replay * 5 + 4)
    np.testing.assert_array_equal(nominal, actions)

    plan = dataclasses.replace(
        config.get_config("pi05_panda_1204_tolerance_flow_alignment"), freeze_filter=nnx.PathContains("frozen"),
    )
    model_def, params = nnx.split(MiniAlignmentModel())
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.sgd(0.1))
    trainable = params.filter(plan.trainable_filter)
    state = utils.TrainState(step=jnp.asarray(1000), params=params, model_def=model_def,
                             opt_state=tx.init(trainable), tx=tx, ema_decay=None)
    grad = lambda value: jax.tree.map(lambda x: jnp.full_like(x, value), trainable)
    updated, metrics = jax.jit(functools.partial(
        train.finish_alignment_accumulation, plan, count=3, log_gradients=True,
    ))(state, (grad(12), grad(-9)), {"loss": jnp.asarray(6.0)})
    assert int(updated.step) == 1001
    assert float(updated.params.parameter.value) == pytest.approx(1.9)
    assert float(metrics["grad_norm/fm"]) == 4.0
    assert float(metrics["grad_norm/consistency"]) == pytest.approx(3.0)
    assert float(metrics["grad_norm"]) == pytest.approx(1.0)


def test_joint13_equal_weight_ignores_padding():
    base = config.get_config("pi05_panda_joint13_balanced_dp2_bs96")
    model = dataclasses.replace(
        base.model, action_loss_groups=(("joint13", 0, 13, 1.0),),
        ttc=dataclasses.replace(base.model.ttc, enabled=False), discrete_state_input=False,
    )
    plan = dataclasses.replace(base, model=model, tolerance_sample_percent=33)
    # A unit error in any active channel must give the same loss, padding gives zero.
    loss, metrics = pi0._grouped_action_loss_with_breakdown(
        jnp.eye(32)[:, None, :], plan.model.action_loss_groups, jnp.ones(32)
    )
    np.testing.assert_allclose(loss[:13], 1 / 13)
    np.testing.assert_array_equal(loss[13:], 0.0)
    np.testing.assert_allclose(metrics["loss/joint13"], loss)
    with pytest.raises(ValueError, match="Joint13"):
        dataclasses.replace(plan, data=dataclasses.replace(plan.data, tolerance_trajectory_action_loss_weight=2.0))


def test_joint13_balanced_accumulation():
    plan = config.get_config("pi05_panda_joint13_balanced_dp2_bs96")
    assert plan.tolerance_balanced_sampling and not plan.model.tolerance_tokens and plan.model.ttc.enabled
    assert plan.data.joint_task_tolerance and plan.fsdp_devices == 1
    assert (plan.expected_device_count, plan.batch_size, plan.gradient_accumulation_steps) == (2, 96, 2)
    chunks = train.alignment_microbatches(jnp.arange(96), 2, 2)
    assert all(chunk.shape == (48,) for chunk in chunks)
    np.testing.assert_array_equal(np.sort(np.concatenate(chunks)), np.arange(96))
    with pytest.raises(ValueError):
        dataclasses.replace(plan, gradient_accumulation_steps=5)
    plan = dataclasses.replace(plan, freeze_filter=nnx.PathContains("frozen"))
    model_def, params = nnx.split(MiniAlignmentModel())
    tx = optax.sgd(0.1)
    trainable = params.filter(plan.trainable_filter)
    state = utils.TrainState(step=jnp.asarray(0), params=params, model_def=model_def,
                             opt_state=tx.init(trainable), tx=tx, ema_decay=None)
    sums = jax.tree.map(lambda x: jnp.full_like(x, 6.0), trainable)
    updated, metrics = train.finish_alignment_accumulation(
        plan, state, sums, {"loss": jnp.asarray(8.0)}, 2, log_gradients=False,
    )
    assert int(updated.step) == 1 and float(metrics["loss"]) == 4.0
    assert float(updated.params.parameter.value) == pytest.approx(1.7)
