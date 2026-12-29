"""Two flow paths, one LaWAM DiT. No tolerance channel ever enters action_encoder."""

# ruff: noqa: SLF001  -- match the original LaWAM head dtype and prefix handling
import math
from typing import NamedTuple

import torch
from torch import nn

from . import ttc

H = ttc.H

LIMIT = math.pi / 6  # Panda 1221, radians
ORDER = ("rx_negative", "rx_positive", "ry_negative", "ry_positive", "rz_negative", "rz_positive")


class Conditions(NamedTuple):
    current: torch.Tensor
    future: torch.Tensor
    vlm: torch.Tensor
    text_valid: torch.Tensor
    embodiment: torch.Tensor
    hz: torch.Tensor


def block_mask(valid: torch.Tensor, n_tol: int) -> torch.Tensor:
    """[batch, query, key], True = visible for diffusers AttnProcessor2_0.

    All prefix tokens follow the action rule too. Otherwise A could read T via
    a prefix token in the next layer. Invalid keys never participate.
    """
    size = valid.size(1)
    if not 0 < n_tol < size:
        raise ValueError("Bad tolerance span")
    tol = torch.arange(size, device=valid.device) >= size - n_tol
    return valid[:, None, :].bool() & (tol[:, None] | ~tol[None, :])


def normalize_bounds(rad):
    if not torch.isfinite(rad).all() or (rad < 0).any() or (rad > LIMIT + 1e-6).any():
        raise ValueError("Panda tolerance must be a finite nonnegative magnitude in [0, pi/6]")
    return rad.clamp_max(LIMIT) * (2.0 / LIMIT) - 1.0


class DualFlow(nn.Module):
    """Only new parameters. The original flow head is passed by reference."""

    def __init__(self, flow):
        super().__init__()
        c = flow.config
        if c.use_state or c.token_independent_noise or not c.use_action_positional_embeddings:
            raise ValueError("Expected Panda no-state, shared flow time, continuous positions")
        if not c.interleave_self_attention or c.num_layers < 2:
            raise ValueError("A -> T requires at least one self-attention layer")
        if c.action_dim != 32 or not math.isclose(c.horizon_sec, 0.8) or flow.action_horizon < H:
            raise ValueError("Expected original 32-wide projection, 0.8 s and >=8 action slots")
        d = c.hidden_dim
        self.tol_encoder = nn.Sequential(nn.Linear(6, d), nn.SiLU(), nn.Linear(d, d))
        self.tol_decoder = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 6))
        self.to(device=flow.cfg_embeddings.device, dtype=flow._compute_dtype())

    def prepare(self, flow, cond, *, training):
        current, future, vlm, text_valid, ids, hz = cond
        dtype = flow._compute_dtype()
        current, future, vlm = (x.to(dtype=dtype) for x in (current, future, vlm))
        b = len(current)
        if hz.shape != (b,) or not torch.all(hz == 10) or ids.shape != (b,) or not torch.all(ids == 25):
            raise ValueError("Require 10 Hz Panda (embodiment 25)")
        if text_valid.shape != vlm.shape[:2] or not text_valid.bool().any(1).all():
            raise ValueError("Invalid VLM padding mask")
        vlm = flow.enc_vlm(vlm)
        null = flow.cfg_embeddings.expand(b, -1, -1)
        if training:
            if flow.config.cfg_drop_prob > 0:
                drop = torch.rand(b, 1, 1, device=current.device) < flow.config.cfg_drop_prob
                future = torch.where(drop, null, future)
            future = future + null * 0.0
        vision = current.new_ones((b, current.size(1) + future.size(1)), dtype=torch.bool)
        masks = {"encoder_attention_mask": torch.cat([vision, text_valid.bool()], dim=1)}
        if flow.config.use_alternate_vldit:
            image = torch.cat([vision, torch.zeros_like(text_valid, dtype=torch.bool)], dim=1)
            masks.update(image_mask=image, vlm_mask=~image)
        # Match the original physical-time grid, distinct from diffusion time.
        seconds = torch.arange(H, device=current.device, dtype=torch.float32)[None] / hz.float()[:, None]
        pos = flow.time_encoder(seconds).to(dtype=dtype)
        prefix, _ = flow._expand_future_tokens(batch_size=b, device=current.device, dtype=dtype)
        return (current, future, vlm, null), masks, pos, prefix, ids

    def velocity(self, flow, prepared, action, tol, bucket, *, guidance=1.0, known=None):
        (current, future, vlm, null), masks, pos, prefix, ids = prepared
        if action.shape != (len(ids), H, 32) or tol.shape != (len(ids), H, 6):
            raise ValueError("Expected two separate H8 streams (32 internal, 6 tolerance)")
        # Only valid H8 tokens enter attention. Keep the original 32-channel
        # action path, including its 25 unsupervised latent coordinates.
        a = flow.action_encoder(action, ids)
        t = self.tol_encoder(tol)
        hidden = torch.cat([a, t] if prefix is None else [prefix, a, t], dim=1)
        start = hidden.size(1) - 2 * H
        if known is not None:
            bucket = ttc.token_buckets(flow, bucket, known, start)
        positions = torch.cat([torch.zeros_like(hidden[:, :start]), pos, pos], dim=1)
        visible = block_mask(torch.ones(hidden.shape[:2], device=hidden.device, dtype=torch.bool), H)

        def predict(goal):
            out = flow.DiT(
                hidden_states=hidden,
                encoder_hidden_states=torch.cat([current, goal, vlm], dim=1),
                timestep=bucket,
                hidden_attention_mask=visible,
                hidden_positional_embeddings=positions,
                **masks,
            )
            a_out, t_out = out[:, start:].split(H, dim=1)
            return flow.action_decoder(a_out, ids), self.tol_decoder(t_out)

        va, vt = predict(future)
        if guidance != 1.0:
            ua, ut = predict(null)
            va, vt = ua + guidance * (va - ua), ut + guidance * (vt - ut)
        return va, vt

    def forward(self, flow, cond, actions, actions_mask, tolerance_rad, *, delays=None):
        b = len(cond.hz)
        if actions.shape != (b, flow.action_horizon, 32) or actions_mask.shape != actions.shape:
            raise ValueError("Wrong padded LaWAM action shape")
        expected = torch.zeros_like(actions_mask, dtype=torch.bool)
        expected[:, :H, :7] = True
        if not torch.equal(actions_mask.bool(), expected):
            raise ValueError("Only the first eight Action7 rows may be supervised")
        if tolerance_rad.shape != (b, H, 6):
            raise ValueError("rotation_tolerance must have shape [B,8,6]")
        dtype, device = flow._compute_dtype(), actions.device
        a = actions[:, :H].to(dtype=dtype)
        if not torch.isfinite(a).all() or (a[..., 7:] != 0).any():
            raise ValueError("Expected finite zero-padded Action7, no packed Joint13")
        t = normalize_bounds(tolerance_rad.to(device=device, dtype=dtype))
        # Preserve the Action7 RNG draw size and the original Beta schedule.
        za = flow.sample_noise(actions.shape, device, dtype)[:, :H]
        time = flow.sample_time(b, device, dtype)[:, None, None]
        zt = flow.sample_noise(t.shape, device, dtype)
        buckets = flow.config.num_timestep_buckets
        bucket = (time[:, 0, 0] * buckets).long().clamp(0, buckets - 1)
        known = None
        if delays is not None:
            known = ttc.prefix_mask(delays, b, device)
            time = torch.where(known[..., None], 1.0, time)
        va, vt = self.velocity(
            flow,
            self.prepare(flow, cond, training=True),
            (1 - time) * za + time * a,
            (1 - time) * zt + time * t,
            bucket,
            known=known,
        )
        # Independent means: no division by a combined 13-channel width.
        ea, et = (va - (a - za))[..., :7], vt - (t - zt)
        if known is not None:
            return ttc.suffix_losses(ea, et, known)
        return ea.square().mean(), et.square().mean()

    @torch.inference_mode()
    def sample(self, flow, cond, *, steps=None, guidance=None, tolerance_noise=None, prior=None, model_space=False):
        steps = flow.config.num_inference_steps if steps is None else steps
        guidance = flow.config.cfg_guidance_scale if guidance is None else guidance
        if not isinstance(steps, int) or steps < 1 or not math.isfinite(guidance):
            raise ValueError("Invalid Euler/CFG options")
        b = len(cond.hz)
        device, dtype = cond.current.device, flow._compute_dtype()
        a = flow.sample_noise((b, flow.action_horizon, 32), device, dtype)[:, :H]
        # Isolate the extra draw so future replans use the same action RNG
        # sequence as Action7. The two noise tensors are distinct.
        if tolerance_noise is None:
            with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                # A separate generator avoids reusing T draws as the next
                # chunk's A draws when the caller seeds just once per episode.
                seed = torch.randint(0, 2**62, (), device=device).item()
                gen = torch.Generator(device=device).manual_seed(seed)
                tolerance_noise = torch.randn((b, H, 6), device=device, dtype=dtype, generator=gen)
        t = tolerance_noise.to(device=device, dtype=dtype)
        if t.shape != (b, H, 6) or not torch.isfinite(t).all():
            raise ValueError("Invalid initial tolerance noise")
        prepared = self.prepare(flow, cond, training=False)
        known = None
        if prior is not None:
            if prior.actions.shape != (b, H, 7) or prior.tolerance.shape != (b, H, 6):
                raise ValueError("Invalid dual-block TTC prefix shapes")
            known = ttc.prefix_mask(prior.lengths, b, device)
            prior = ttc.Prior(prior.actions.to(a), prior.tolerance.to(t), prior.lengths)
            a, t = prior.clamp(known, a, t)
        for i in range(steps):
            bucket = torch.full(
                (b,), int(i / steps * flow.config.num_timestep_buckets), device=device, dtype=torch.long
            )
            va, vt = self.velocity(flow, prepared, a, t, bucket, guidance=guidance, known=known)
            a, t = a + (1.0 / steps) * va, t + (1.0 / steps) * vt
            if prior is not None:
                a, t = prior.clamp(known, a, t)
        if not torch.isfinite(a).all() or not torch.isfinite(t).all():
            raise FloatingPointError("Nonfinite dual-token output")
        return a[..., :7], t if model_space else (t.clamp(-1, 1) + 1.0) * (LIMIT / 2.0)
