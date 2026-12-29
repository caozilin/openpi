"""Continuous BEAST for LIBERO. See arXiv:2506.06072 §4 and Appendix D."""

import dataclasses
import functools

import jax.numpy as jnp
import numpy as np
from scipy.interpolate import BSpline


@dataclasses.dataclass(frozen=True)
class BeastConfig:
    tokens: int = 8
    degree: int = 4
    ridge: float = 1e-4
    anchor: bool = True

    def validate(self, horizon):
        if not 1 <= self.tokens <= horizon or not 1 <= self.degree < self.tokens + int(self.anchor):
            raise ValueError("Invalid BEAST token count or degree")
        if not np.isfinite(self.ridge) or self.ridge <= 0:
            raise ValueError("BEAST ridge must be finite and positive")


@functools.lru_cache(maxsize=32)
def matrices(config: BeastConfig, horizon: int, *, gripper: bool):
    """Only host arrays are cached. JAX embeds them as constants, never checkpoint parameters."""
    config.validate(horizon)
    fixed = int(config.anchor and not gripper)
    degree = 0 if gripper else config.degree
    n = config.tokens + fixed
    knots = np.r_[np.zeros(degree), np.linspace(0, 1, n - degree + 1), np.ones(degree)]
    # The previous action lives at t=0. Return only t=1..H for anchored arms.
    u = np.linspace(0, 1, horizon + fixed)[fixed:]
    phi = BSpline(knots, np.eye(n), degree)(u)
    start = phi[:, :1] if fixed else np.zeros((horizon, 1))
    basis = phi[:, fixed:]
    fit = np.linalg.solve(basis.T @ basis + config.ridge * np.eye(config.tokens), basis.T)
    # Exact symmetric bound on each ridge coefficient for inputs and anchor in [-1,1].
    # Unlike mutable per-batch extrema, this is invariant to device count and resume order.
    scale = np.abs(fit).sum(axis=1, keepdims=True) + np.abs(fit @ start)
    return tuple(x.astype(np.float32) for x in (basis, start, fit, np.maximum(scale, 0.02)))


def _arm_start(config, previous, batch_shape):
    if not config.anchor:
        return 0.0
    if previous is None or previous.shape != (*batch_shape, 6):
        raise ValueError("Anchored BEAST requires the previous normalized Cartesian delta [...,6]")
    return jnp.clip(previous[..., None, :], -1, 1)


def encode(config, actions, previous=None):
    """Normalized Hx32 actions -> Kx32 continuous flow targets."""
    horizon, dim = actions.shape[-2:]
    anchor = _arm_start(config, previous, actions.shape[:-2])
    _, start, fit, scale = matrices(config, horizon, gripper=False)
    _, _, grip_fit, grip_scale = matrices(config, horizon, gripper=True)
    x = jnp.clip(actions[..., :7], -1, 1)
    arm = (fit @ (x[..., :6] - start * anchor)) / scale
    grip = (grip_fit @ x[..., 6:7]) / grip_scale
    return jnp.concatenate((arm, grip, jnp.zeros((*arm.shape[:-1], dim - 7), dtype=arm.dtype)), axis=-1)


def decode(config, controls, horizon, previous=None):
    """Recover normalized actions before the ordinary LIBERO inverse quantile transform."""
    if controls.shape[-2] != config.tokens:
        raise ValueError("Wrong BEAST control sequence length")
    anchor = _arm_start(config, previous, controls.shape[:-2])
    basis, start, _, scale = matrices(config, horizon, gripper=False)
    grip_basis, _, _, grip_scale = matrices(config, horizon, gripper=True)
    c = jnp.clip(controls[..., :7], -1, 1)
    arm = basis @ (c[..., :6] * scale) + start * anchor
    grip = grip_basis @ (c[..., 6:7] * grip_scale)
    padding = jnp.zeros((*arm.shape[:-1], controls.shape[-1] - 7), dtype=arm.dtype)
    return jnp.concatenate((arm, grip, padding), axis=-1)
