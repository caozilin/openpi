"""CPU tests run the actual LaWAM flow and diffusers attention, with tiny widths."""

import os
from pathlib import Path
import sys

import pytest
import torch

from .dual_flow import LIMIT
from .dual_flow import Conditions
from .dual_flow import DualFlow
from .dual_flow import H
from .dual_flow import block_mask
from .dual_flow import normalize_bounds

# Avoid importing the VLM/dataset trainers just to run the DiT.
root = Path(os.getenv("LAWAM_ROOT", Path(__file__).resolve().parents[3] / "LaWAM"))
sys.path.insert(0, str(root / "starVLA/model/framework"))
from vlas.flowmatching_expert import ConditionalFlowMatchingConfig  # noqa: E402
from vlas.flowmatching_expert import ConditionalFlowMatchingHead  # noqa: E402

sys.path.pop(0)


def make(*, alternate=True, prefix=2):
    torch.manual_seed(12)
    c = ConditionalFlowMatchingConfig(
        action_dim=32,
        hidden_dim=32,
        num_layers=4,
        attention_heads=4,
        vision_dim=16,
        vlm_dim=12,
        num_vision_tokens=3,
        num_target_vision_tokens=prefix,
        use_alternate_vldit=alternate,
        use_state=False,
        horizon_sec=0.8,
        num_inference_steps=4,
    )
    flow = ConditionalFlowMatchingHead(c).eval()
    flow.action_horizon = 50
    cond = Conditions(
        torch.randn(2, 3, 16),
        torch.randn(2, 3, 16),
        torch.randn(2, 5, 12),
        torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]]),
        torch.full((2,), 25),
        torch.full((2,), 10.0),
    )
    return flow, DualFlow(flow).eval(), cond


def targets():
    a = torch.zeros(2, 50, 32)
    a[:, :H, :7] = torch.randn(2, H, 7)
    mask = torch.zeros_like(a, dtype=torch.bool)
    mask[:, :H, :7] = True
    return a, mask, torch.rand(2, H, 6) * LIMIT


@pytest.mark.parametrize(
    ("alternate", "prefix", "cfg"), [(True, 0, 1.0), (True, 2, 1.6), (False, 2, 1.0), (False, 0, 1.6)]
)
def test_action_parity_and_guidance(alternate, prefix, cfg):
    flow, dual, c = make(alternate=alternate, prefix=prefix)
    torch.manual_seed(700)
    base = flow.sample_actions_cfg(
        h_t=c.current,
        h_t1_star=c.future,
        h_vlm=c.vlm,
        action_hz=c.hz,
        embodiment_id=c.embodiment,
        state=None,
        state_mask=None,
        cfg_scale=cfg,
        attention_mask=c.text_valid,
    )
    rng = torch.get_rng_state()
    assert base.shape == (2, H, 32)
    torch.manual_seed(700)
    a, t = dual.sample(flow, c, guidance=cfg)
    assert torch.equal(rng, torch.get_rng_state())
    torch.testing.assert_close(a, base[:, :, :7], rtol=2e-5, atol=2e-6)
    assert t.shape == (2, H, 6)
    assert (t >= 0).all()
    assert (t <= LIMIT).all()
    torch.manual_seed(700)
    aa, tt = dual.sample(flow, c, guidance=cfg, tolerance_noise=torch.ones_like(t) * 4)
    torch.testing.assert_close(aa, a, rtol=0, atol=0)
    assert not torch.equal(tt, t)


def test_gradient_direction_and_padding():
    flow, dual, c = make()
    a, t = torch.randn(2, H, 32, requires_grad=True), torch.randn(2, H, 6, requires_grad=True)
    step = torch.tensor([50, 300])
    v, w = dual.velocity(flow, dual.prepare(flow, c, training=False), a, t, step)
    (da_dt,) = torch.autograd.grad(v.square().mean(), t, retain_graph=True)
    (dt_da,) = torch.autograd.grad(w.square().mean(), a)
    assert torch.count_nonzero(da_dt) == 0
    assert dt_da.abs().max() > 0
    mask = block_mask(torch.tensor([[1, 1, 0, 1, 1]], dtype=torch.bool), 2)
    assert not mask[:, :3, 3:].any()
    assert mask[:, 3:, :2].all()
    assert not mask[:, :, 2].any()
    corrupted = c.vlm.clone()
    corrupted[~c.text_valid.bool()] = 1e4
    p = dual.prepare(flow, c._replace(vlm=corrupted), training=False)
    for before, after in zip((v, w), dual.velocity(flow, p, a, t, step), strict=True):
        torch.testing.assert_close(before, after)


def test_both_losses_and_trainable_shared_weights():
    flow, dual, c = make()
    a, m, t = targets()
    torch.manual_seed(90)
    old = flow(
        h_t=c.current,
        h_t1_star=c.future,
        h_vlm=c.vlm,
        action_hz=c.hz,
        embodiment_id=c.embodiment,
        state=None,
        state_mask=None,
        actions=a,
        actions_mask=m,
        attention_mask=c.text_valid,
    )
    torch.manual_seed(90)
    act, tol = dual(flow, c, a, m, t)
    torch.testing.assert_close(act, old)
    act.backward(retain_graph=True)
    assert all(p.grad is None or not p.grad.any() for p in dual.parameters())
    flow.zero_grad(set_to_none=True)
    tol.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max() > 0 for p in dual.parameters())
    assert any(p.grad is not None and p.grad.abs().max() > 0 for p in flow.DiT.parameters())
    flow.requires_grad_(requires_grad=False)
    flow.zero_grad(set_to_none=True)
    optim = torch.optim.AdamW(dual.parameters(), lr=1e-3)
    optim.zero_grad()
    before = dual.tol_encoder[0].weight.detach().clone()
    dual(flow, c, a, m, t)[1].backward()
    optim.step()
    assert not torch.equal(before, dual.tol_encoder[0].weight)
    assert all(p.grad is None for p in flow.parameters())


def test_reject_packed_or_invalid_labels():
    f, d, c = make()
    a, m, t = targets()
    assert normalize_bounds(torch.tensor([0.0, LIMIT])).tolist() == [-1.0, 1.0]
    with pytest.raises(ValueError, match="rotation_tolerance"):
        d(f, c, a, m, t[:, :7])
    with pytest.raises(ValueError, match="finite nonnegative"):
        d(f, c, a, m, t + LIMIT)
    m[:, 0, 7:13] = True
    with pytest.raises(ValueError, match="Action7"):
        d(f, c, a, m, t)
