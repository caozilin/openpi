"""Opt-in LaWAM wrapper. No changes to starVLA, Action7 checkpoints or the simulator."""

# ruff: noqa: SLF001  -- reuse the pinned LaWAM backend stages verbatim
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from . import ttc
from .dual_flow import LIMIT
from .dual_flow import ORDER
from .dual_flow import Conditions
from .dual_flow import DualFlow
from .dual_flow import H
from .panda import read
from .panda import reference

FORMAT = "panda-lawam-dual-flow-v1"


def restore_parameters(module, path):
    """Action7 checkpoints contain named parameters only, *not* all buffers."""
    weights = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    params = dict(module.named_parameters())
    if params.keys() != weights.keys():
        raise ValueError("Parameter names differ from the Action7 model")
    with torch.no_grad():
        for name, param in params.items():
            value = weights[name]
            if value.shape != param.shape or value.dtype != param.dtype:
                raise ValueError(f"Wrong parameter shape/dtype: {name}")
            if not torch.isfinite(value).all():
                raise ValueError(f"Nonfinite checkpoint: {name}")
            param.copy_(value)


class TaskTolPolicy(nn.Module):
    def __init__(self, framework, *, frozen=True, weight=1.0, ttc_enabled=False):
        super().__init__()
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("Tolerance loss weight must be positive")
        self.base = framework
        self.frozen = frozen
        self.ttc_enabled = ttc_enabled
        self.weight = weight
        backend = framework.policy_backend
        if backend.model_cfg.flow_only_mode:
            raise ValueError("Use the Panda Action7 recipe with flow_only_mode=False")
        self.dual = DualFlow(backend.flow)
        if frozen:
            self.base.requires_grad_(requires_grad=False).eval()

    def train(self, mode=True):  # noqa: FBT002 - nn.Module contract
        super().train(mode)
        if self.frozen:
            self.base.eval()
        return self

    def forward(self, batch, *, training_step=None, total_training_steps=None):
        backend = self.base.policy_backend
        cfg = backend.model_cfg
        # Do not pass labels through the visual encoder, query builder or action projection.
        target = batch["rotation_tolerance"]
        delays, metrics = None, {}
        if self.ttc_enabled:
            delays, metrics = ttc.training_delays(training_step, total_training_steps, target)
        p = backend._prepare_train_batch(batch={k: v for k, v in batch.items() if k != "rotation_tolerance"})
        enc = backend._run_shared_encoding_train(
            prepared_batch=p, source="TaskTolPolicy.forward", lam_features_with_no_grad=True
        )
        zero = enc.h_t.new_zeros((), dtype=torch.float32)
        perceptual, distill = zero, zero
        if not self.frozen:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=enc.h_t.is_cuda):
                if cfg.future_prediction:
                    perceptual = functional.mse_loss(enc.h_t1_pred, enc.h_t1_gt)
                if cfg.enable_loss_distill:
                    distill = backend._compute_distill_loss(
                        pred_latent=enc.pred_action_emb,
                        primary_video=p["primary_video"],
                        embodiment_id=p["embodiment_id"],
                    )

        def repeat(x):
            return x.repeat(int(cfg.repeated_diffusion_steps), *([1] * (x.ndim - 1)))

        # Use the same future conditioning schedule and repeat order as LaWAM.
        future = backend._build_flow_future_condition(h_t1_pred=repeat(enc.h_t1_pred), h_t1_gt=repeat(enc.h_t1_gt))
        cond = Conditions(
            repeat(enc.h_t),
            future,
            repeat(enc.h_vlm),
            repeat(p["attention_mask"] == 1),
            repeat(p["embodiment_id"]),
            repeat(p["action_hz"]),
        )
        with torch.autocast("cuda", enabled=False):
            act, tol = self.dual(
                backend.flow,
                cond,
                repeat(p["actions"]),
                repeat(p["actions_mask"]),
                repeat(target),
                delays=repeat(delays) if delays is not None else None,
            )
        total = self.weight * tol
        if not self.frozen:
            total = total + act + cfg.perceptual_weight * perceptual + cfg.lam_encoder_distill_weight * distill
        return {
            "total_loss": total,
            "loss_flow": act,
            "loss_tolerance": tol,
            "loss_perceptual": perceptual,
            "loss_distill": distill,
            **metrics,
        }

    @torch.inference_mode()
    def predict_action(
        self, examples, *, guidance_scale=None, num_inference_steps=None, tolerance_noise=None, prior=None
    ):
        if self.training:
            raise RuntimeError("Call eval() before inference")
        if prior is not None and not self.ttc_enabled:
            raise ValueError("Prior requires a TTC checkpoint")
        backend = self.base.policy_backend
        batch = self.base.policy_infer_batch_builder.build_infer_batch(examples)
        p = backend._prepare_infer_batch(batch=batch)
        enc = backend._run_shared_encoding_infer(
            prepared_batch=p, source="TaskTolPolicy.predict_action", lam_features_with_no_grad=False
        )
        cond = Conditions(
            enc.h_t, enc.h_t1_pred, enc.h_vlm, p["attention_mask"] == 1, p["embodiment_id"], p["action_hz"]
        )
        with torch.autocast("cuda", enabled=False):
            a, t = self.dual.sample(
                backend.flow,
                cond,
                steps=num_inference_steps,
                guidance=guidance_scale,
                tolerance_noise=tolerance_noise,
                prior=prior,
                model_space=True,
            )
        result = {
            "normalized_actions": a.float().cpu().numpy(),
            "rotation_tolerance": ((t.clamp(-1, 1) + 1.0) * (LIMIT / 2.0)).float().cpu().numpy(),
        }
        if self.ttc_enabled:
            result["normalized_tolerance"] = t.float().cpu().numpy()
        return result

    def get_server_metadata(self):
        return {"ttc": ttc.protocol()} if self.ttc_enabled else {}

    def infer(self, obs):
        """One native LaWAM example per chunk request from TTCActionChunkBroker."""
        return predict(self, obs)

    def reset(self):
        """The client owns the committed prefix and resets it between episodes."""


def build_model(action7, *, frozen=True, weight=1.0, ttc_enabled=False):
    """Load the original base first to initialize its buffers, then the Panda parameters."""
    base = reference("model").load_base()
    restore_parameters(base, action7)
    if not frozen:
        from starVLA.model.framework.latent_world.runtime.freeze_policy import apply_policy_freeze
        from starVLA.model.framework.latent_world.runtime.freeze_policy import parse_policy_freeze_config

        base.requires_grad_(requires_grad=True)
        apply_policy_freeze(base.policy_backend, parse_policy_freeze_config(read("config.json")["freeze"]))
    return TaskTolPolicy(base, frozen=frozen, weight=weight, ttc_enabled=ttc_enabled)


def load_policy(checkpoint, *, action7=None):
    """A frozen-head checkpoint requires its original Action7 parent."""
    path = Path(checkpoint)
    bundle = torch.load(path / "tolerance.pt", weights_only=True, map_location="cpu")
    if (bundle["format"], bundle["order"], bundle["limit"], bundle["horizon"]) != (FORMAT, ORDER, LIMIT, H):
        raise ValueError("Incompatible tolerance checkpoint")
    if bundle["frozen"]:
        if action7 is None:
            raise ValueError("Pass the Action7 parent file")
        if sha256(action7) != bundle["parent_sha256"]:
            raise ValueError("Wrong Action7 parent")
    else:
        action7 = path / "action7.pt"
    policy = build_model(action7)
    if bundle.get("ttc") is not None:
        if bundle["ttc"] != ttc.protocol():
            raise ValueError("Incompatible TTC checkpoint protocol")
        policy.ttc_enabled = True
    policy.dual.load_state_dict(bundle["dual"], strict=True)
    return policy.eval()


def sha256(path):
    import hashlib

    with open(path, "rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def predict(policy, example, stats=None, **kwargs):
    """Server side: return one native MuJoCo policy result. EMA stays in the controller."""
    example = dict(example)
    request = example.pop("_ttc", None)
    if request is not None:
        if not policy.ttc_enabled:
            raise ValueError("TTC requests require a TTC checkpoint")
        kwargs["prior"] = ttc.parse_request(request)
    if stats is None:
        stats = read("stats.json")
    output = policy.predict_action([example], **kwargs)
    a = np.asarray(output["normalized_actions"], np.float32)
    rad = np.asarray(output["rotation_tolerance"], np.float32)
    if a.shape != (1, H, 7) or rad.shape != (1, H, 6):
        raise ValueError("Expected independent Action7 and six-bound streams")
    lo, hi = (np.asarray(stats[k], np.float32) for k in ("q01", "q99"))
    if lo.shape != (7,) or hi.shape != (7,) or not (hi > lo).all():
        raise ValueError("Use the original Action7 statistics")
    actions = lo + (np.clip(a[0], -1, 1) + 1) * 0.5 * (hi - lo)
    actions[:, 6] = a[0, :, 6]
    if not np.isfinite(actions).all() or not np.isfinite(rad).all() or (rad < 0).any() or (rad > LIMIT + 1e-6).any():
        raise ValueError("Invalid control output")
    result = {"actions": actions, "rotation_tolerance": rad[0]}
    if request is not None:
        blocks = {"actions": a[0].copy(), "rotation_tolerance": output["normalized_tolerance"][0].copy()}
        result["ttc"] = {"version": 1, "space": "model_normalized", "blocks": blocks}
    return result
