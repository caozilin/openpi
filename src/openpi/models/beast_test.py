import dataclasses

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openpi import transforms
from openpi.models import beast
from openpi.models import tokenizer
from openpi.policies import libero_policy
from openpi.training import config

NAME = "pi05_libero_beast_singleview_7gpu_bs84"


@pytest.mark.parametrize("anchor", [False, True])
def test_ridge_and_decode(anchor):
    cfg = beast.BeastConfig(anchor=anchor)
    rng = np.random.default_rng(42)
    actions = rng.uniform(-1, 1, (3, 16, 32)).astype(np.float32)
    prev = rng.uniform(-1, 1, (3, 6)).astype(np.float32) if anchor else None
    controls = jax.jit(lambda x, p: beast.encode(cfg, x, p))(actions, prev)
    assert controls.shape == (3, 8, 32)
    assert np.abs(controls).max() <= 1.00001
    decoded = jax.jit(lambda c, p: beast.decode(cfg, c, 16, p))(controls, prev)
    basis, start, _, scale = beast.matrices(cfg, 16, gripper=False)
    np.testing.assert_allclose(basis.sum(1) + start[:, 0], 1, atol=1e-6)
    offset = start * prev[:, None, :] if anchor else 0
    design = np.vstack((basis, np.eye(8) * np.sqrt(cfg.ridge)))
    for i, y in enumerate(actions[..., :6] - offset):
        reference = np.linalg.lstsq(design, np.vstack((y, np.zeros((8, 6)))), rcond=None)[0]
        np.testing.assert_allclose(controls[i, :, :6] * scale, reference, atol=3e-6)
    np.testing.assert_allclose(decoded[:, ::2, 6], decoded[:, 1::2, 6])
    np.testing.assert_array_equal(decoded[..., 7:], 0)
    if anchor:
        assert 0 < start[0, 0] < 1
        assert start[-1, 0] == 0
        with pytest.raises(ValueError, match="previous"):
            beast.decode(cfg, controls, 16)


def test_single_view_history_and_reset(monkeypatch):
    cfg = config.get_config(NAME)
    base = config.get_config("pi05_libero_nominal_singleview_7gpu_bs84")
    assert base.model.beast is None
    assert dataclasses.replace(cfg.model, beast=None) == base.model
    assert (cfg.expected_device_count, cfg.fsdp_devices, cfg.batch_size, cfg.num_train_steps) == (7, 1, 84, 15000)
    assert cfg.data.main_view_only
    assert cfg.model.training_image_keys == ("base_0_rgb",)
    monkeypatch.setattr(tokenizer, "PaligemmaTokenizer", lambda *_: None)
    data = cfg.data.create(cfg.assets_dirs, cfg.model)
    assert data.use_quantile_norm
    stats = transforms.NormStats(mean=np.zeros(7), std=np.ones(7), q01=-np.ones(7), q99=np.ones(7) * 2)
    transform = transforms.compose(
        [
            *data.data_transforms.inputs,
            transforms.Normalize({"actions": stats}, use_quantiles=True),
            *data.model_transforms.inputs[-2:],
        ]
    )
    raw = libero_policy.make_libero_example()
    raw.pop("observation/wrist_image")
    actions = np.ones((17, 7), np.float32)
    for first in [True, False]:
        batch = transforms.compose(data.repack_transforms.inputs)(
            {
                "image": raw["observation/image"],
                "state": raw["observation/state"],
                "prompt": raw["prompt"],
                "actions": actions,
                "actions_is_pad": np.arange(17) == (0 if first else -1),
            }
        )
        train = transform(batch)
        infer = transform({**raw, "_beast_previous_action": np.zeros(7) if first else actions[0]})
        assert train["actions"].shape == (16, 32)
        assert "actions" not in infer
        assert tuple(infer["image"]) == ("base_0_rgb",)
        np.testing.assert_allclose(train["beast_previous"], infer["beast_previous"])
        assert (train["beast_previous"][0] < 0) == first
        np.testing.assert_array_equal(actions, 1)


def test_model_shapes_and_gradient():
    cfg = config.get_config(NAME).model
    key = jax.random.key(7)
    base = nnx.eval_shape(dataclasses.replace(cfg, beast=None).create, key)
    policy = nnx.eval_shape(cfg.create, key)
    assert jax.tree.map(lambda x: x.shape, nnx.state(base).to_pure_dict()) == jax.tree.map(
        lambda x: x.shape, nnx.state(policy).to_pure_dict()
    )
    obs = cfg.fake_obs()
    obs = dataclasses.replace(
        obs, images={"base_0_rgb": obs.images["base_0_rgb"]}, image_masks={"base_0_rgb": obs.image_masks["base_0_rgb"]}
    )

    def forward(m, obs, a):
        loss, _ = m.compute_loss_with_breakdown(key, obs, a, train=True)
        return loss, m.sample_actions(key, obs, noise=a, num_steps=1)

    loss, result = nnx.eval_shape(forward, policy, obs, cfg.fake_act())
    assert loss.shape == (1, 8)
    assert result.shape == (1, 16, 32)
    grad = jax.grad(lambda x: beast.decode(cfg.beast, x, 16, obs.beast_previous).sum())(jnp.zeros((1, 8, 32)))
    assert jnp.isfinite(grad).all()
    assert jnp.all(grad[..., :7] > 0)


def test_jit_training_and_policy(monkeypatch):
    from openpi.models import gemma
    from openpi.models import rtc_test
    from openpi.models import siglip
    from openpi.policies import policy

    monkeypatch.setattr(gemma, "PALIGEMMA_VOCAB_SIZE", 32)
    monkeypatch.setattr(gemma, "get_config", lambda variant: gemma.Config(32, 1, 64, 2, 1, 16))
    monkeypatch.setattr(siglip, "Module", lambda **kwargs: rtc_test.TinyImage(kwargs["num_classes"]))
    cfg = dataclasses.replace(config.get_config(NAME).model, dtype="float32", max_token_len=4)
    key = jax.random.key(42)
    net = cfg.create(key)
    obs = cfg.fake_obs()
    actions = cfg.fake_act()

    def objective(module):
        return module.compute_loss(key, obs, actions, train=True).mean()

    loss, grads = nnx.jit(nnx.value_and_grad(objective))(net)
    assert np.isfinite(loss)
    assert np.any(grads.action_out_proj.kernel.value != 0)
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(grads))
    client = policy.Policy(
        net,
        transforms=[
            libero_policy.LiberoInputs(cfg.model_type, main_view_only=True, beast_anchor=True),
            transforms.PadStatesAndActions(32),
            libero_policy.SplitBeastHistory(16),
            lambda data: {k: v for k, v in data.items() if k != "prompt"},
        ],
        output_transforms=[libero_policy.LiberoOutputs()],
        sample_kwargs={"num_steps": 2},
    )
    assert client.metadata["beast"]["anchor"]
    frame = libero_policy.make_libero_example()
    frame.pop("observation/wrist_image")
    frame["_beast_previous_action"] = np.zeros(7, np.float32)
    noise = np.random.default_rng(5).normal(size=(16, 32)).astype(np.float32)
    chunk = client.infer(frame, noise=noise)["actions"]
    assert chunk.shape == (16, 7)
    assert np.isfinite(chunk).all()
    np.testing.assert_allclose(client.infer(frame, noise=noise[:8])["actions"], chunk, atol=1e-5)
    frame["_beast_previous_action"] = np.ones(7, np.float32)
    next_chunk = client.infer(frame, noise=noise)["actions"]
    assert not np.allclose(chunk[0, :6], next_chunk[0, :6])
    np.testing.assert_allclose(chunk[-1], next_chunk[-1])


def test_checkpoint_codec_identity(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from openpi.training import checkpoints

    cfg = config.get_config(NAME).model
    base = dataclasses.replace(cfg, beast=None)
    with pytest.raises(ValueError, match="BEAST configuration"):
        checkpoints.check_beast_checkpoint(tmp_path, cfg)
    assets = tmp_path / "assets"
    assets.mkdir()
    manager = SimpleNamespace(save=lambda step, items: items["assets"](assets))
    loader = SimpleNamespace(data_config=lambda: SimpleNamespace(norm_stats=None))
    monkeypatch.setattr(checkpoints, "_split_params", lambda state: (None, None))
    checkpoints.save_state(manager, None, loader, 5, beast_metadata=checkpoints.beast_metadata(cfg))
    checkpoints.check_beast_checkpoint(tmp_path, cfg)
    for other in (base, dataclasses.replace(cfg, beast=beast.BeastConfig(degree=3))):
        with pytest.raises(ValueError, match="BEAST configuration"):
            checkpoints.check_beast_checkpoint(tmp_path, other)
