"""Integration with the real DiT and a lightweight stand-in for visual encoding."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from .dual_flow import LIMIT
from .dual_flow import H
from .policy import TaskTolPolicy
from .policy import predict
from .policy import restore_parameters
from .test_dual_flow import make
from .test_dual_flow import targets
from .train import save


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.flow, _, self.c = make()
        self.model_cfg = SimpleNamespace(
            flow_only_mode=False,
            repeated_diffusion_steps=2,
            enable_loss_distill=True,
            future_prediction=True,
            perceptual_weight=0.1,
            lam_encoder_distill_weight=0.1,
        )

    def _prepare_train_batch(self, batch):
        assert "rotation_tolerance" not in batch
        return batch

    def _prepare_infer_batch(self, batch):
        return batch

    def _run_shared_encoding_train(self, **kwargs):
        return SimpleNamespace(
            h_t=self.c.current,
            h_t1_pred=self.c.future,
            h_t1_gt=self.c.current,
            h_vlm=self.c.vlm,
            pred_action_emb=self.c.vlm,
        )

    def _run_shared_encoding_infer(self, **kwargs):
        return SimpleNamespace(h_t=self.c.current[:1], h_t1_pred=self.c.future[:1], h_vlm=self.c.vlm[:1])

    def _build_flow_future_condition(self, h_t1_pred, h_t1_gt):
        assert torch.equal(h_t1_pred, self.c.future.repeat(2, 1, 1))
        return h_t1_pred

    def _compute_distill_loss(self, **kwargs):
        return kwargs["pred_latent"].square().mean()


def setup(frozen):
    base = nn.Module()
    b = base.policy_backend = Backbone()
    c = b.c
    a, m, t = targets()
    batch = {
        "actions": a,
        "actions_mask": m,
        "rotation_tolerance": t,
        "attention_mask": c.text_valid,
        "embodiment_id": c.embodiment,
        "action_hz": c.hz,
        "primary_video": c.current,
    }
    base.policy_infer_batch_builder = SimpleNamespace(
        build_infer_batch=lambda ex: {
            k: v[:1] for k, v in batch.items() if k in ("attention_mask", "embodiment_id", "action_hz")
        }
    )
    policy = TaskTolPolicy(base, frozen=frozen, weight=0.4)
    return policy, batch


@pytest.mark.parametrize("frozen", [True, False])
def test_policy_training_checkpoint_and_predict(tmp_path, frozen, monkeypatch):
    p, b = setup(frozen)
    p.train()
    assert p.base.training != frozen
    losses = p(b)
    expected = 0.4 * losses["loss_tolerance"]
    if not frozen:
        expected = expected + losses["loss_flow"] + 0.1 * losses["loss_perceptual"] + 0.1 * losses["loss_distill"]
    torch.testing.assert_close(losses["total_loss"], expected)
    losses["total_loss"].backward()
    assert all(v.grad is not None for v in p.dual.parameters())
    assert any(v.grad is not None for v in p.base.parameters()) != frozen
    optim = torch.optim.AdamW([v for v in p.parameters() if v.requires_grad], lr=1e-3)
    optim.step()
    from . import policy

    parent = tmp_path / "parent.pt"
    torch.save(dict(p.base.named_parameters()), parent)
    save(p, p, tmp_path, 1, policy.sha256(parent), 0, 1)

    def load(path):
        restored, _ = setup(frozen=True)
        restore_parameters(restored.base, path)
        return restored

    monkeypatch.setattr(policy, "build_model", load)
    restored = policy.load_policy(tmp_path / "step_00001", action7=parent)
    torch.manual_seed(11)
    out = predict(p.eval(), {})
    torch.manual_seed(11)
    new = predict(restored, {})
    assert out["actions"].shape == (8, 7)
    assert out["rotation_tolerance"].shape == (8, 6)
    for k in out:
        assert np.isfinite(out[k]).all()
        np.testing.assert_array_equal(out[k], new[k])
    if frozen:
        with pytest.raises(ValueError, match="Wrong Action7 parent"):
            policy.load_policy(tmp_path / "step_00001", action7=tmp_path / "step_00001/tolerance.pt")


def test_real_control_contract():
    pytest.importorskip("tasktol")
    from tasktol.benchmark.runner import _policy_steps

    p, _ = setup(frozen=True)
    out = predict(p.eval(), {})
    steps = _policy_steps(out)
    assert len(steps) == H
    for i, row in enumerate(steps):
        np.testing.assert_allclose(row.rotation_tolerance_rad, out["rotation_tolerance"][i])
        assert np.max(row.rotation_tolerance_rad) <= LIMIT + 1e-6


def test_data_sample():
    import os

    if not os.getenv("DATA"):
        pytest.skip("Set DATA to the 1221 root to decode both cameras")
    from .panda import Windows
    from .panda import labels
    from .panda import read

    samples, targets_rad = next(iter(Windows(0, 1, 3)))
    assert sum(x["source"] for x in samples) == 1
    for sample, t in zip(samples, targets_rad, strict=True):
        rel, k = sample["window"]
        assert sample["action"].shape == (8, 7)
        assert t.shape == (8, 6)
        assert sample["primary_videos"].shape == (1, 2, 3, 256, 256)
        assert sample["wrist_images"].shape == (1, 3, 256, 256)
        torch.testing.assert_close(t, labels(os.environ["DATA"], rel)[k : k + 8])
    assert len(read("episodes.json")) == 800


def parity_report():
    from .verify import check

    policy, _ = setup(frozen=True)
    b = policy.base.policy_backend
    c = b.c

    def original(examples):
        result = b.flow.sample_actions_cfg(
            h_t=c.current[:1],
            h_t1_star=c.future[:1],
            h_vlm=c.vlm[:1],
            action_hz=c.hz[:1],
            embodiment_id=c.embodiment[:1],
            state=None,
            state_mask=None,
            cfg_scale=b.flow.config.cfg_guidance_scale,
            attention_mask=c.text_valid[:1],
        )
        return {"normalized_actions": result.cpu().numpy()}

    policy.base.predict_action = original
    return check(policy, {}, 11)


def test_parity_gate():
    report, t = parity_report()
    assert report["max_abs_action_when_t_noise_changed"] == 0
    assert report["max_abs_t_change_rad"] > 0
    assert t.shape == (H, 6)


def test_real_input_for_verification():
    import os

    if not os.getenv("DATA"):
        pytest.skip("Set DATA for the 1221 verification input")
    from .verify import window

    example, target, path = window(0, 0)
    assert path
    assert example["primary_image"][0].shape == (256, 256, 3)
    assert example["wrist_image"][0].shape == (256, 256, 3)
    assert example["primary_image"][0].dtype == np.uint8
    assert target.shape == (8, 6)
    with pytest.raises(ValueError, match="H8"):
        window(0, -1)


if __name__ == "__main__":
    import json
    import sys

    import diffusers

    report, _ = parity_report()
    report.update(
        python=sys.version.split()[0],
        torch=torch.__version__,
        diffusers=diffusers.__version__,
        cuda_available=torch.cuda.is_available(),
        scope="tiny original LaWAM AlternateVLDiT with simulated visual encoding, random untrained weights",
        hidden_dim=32,
        layers=4,
        euler_steps=4,
    )
    print(json.dumps(report, indent=2))
