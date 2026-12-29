from collections.abc import Sequence
import logging
import pathlib
import time
from typing import Any, TypeAlias

import flax
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy
import torch
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils

BasePolicy: TypeAlias = _base_policy.BasePolicy


class Policy(BasePolicy):
    def __init__(
        self,
        model: _model.BaseModel,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        pytorch_device: str = "cpu",
        is_pytorch: bool = False,
    ):
        """Initialize the Policy.

        Args:
            model: The model to use for action sampling.
            rng: Random number generator key for JAX models. Ignored for PyTorch models.
            transforms: Input data transformations to apply before inference.
            output_transforms: Output data transformations to apply after inference.
            sample_kwargs: Additional keyword arguments to pass to model.sample_actions.
            metadata: Additional metadata to store with the policy.
            pytorch_device: Device to use for PyTorch models (e.g., "cpu", "cuda:0").
                          Only relevant when is_pytorch=True.
            is_pytorch: Whether the model is a PyTorch model. If False, assumes JAX model.
        """
        self._model = model
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = dict(metadata or {})
        self._is_pytorch_model = is_pytorch
        self._pytorch_device = pytorch_device
        beast = getattr(model, "beast", None)
        if beast is not None:
            self._metadata["beast"] = {"anchor": beast.anchor, "tokens": beast.tokens, "degree": beast.degree}
        self._ttc = getattr(model, "ttc", None)
        if self._ttc is not None and self._ttc.enabled:
            if is_pytorch:
                raise ValueError("TTC serving currently supports JAX only")
            if any(isinstance(transform, _transforms.DeltaActions) for transform in transforms):
                raise ValueError("TTC client priors require observation-independent action coordinates")
            self._metadata["ttc"] = {
                "version": 1,
                "space": "model_normalized",
                "action_horizon": model.action_horizon,
                "max_delay": self._ttc.max_delay,
                "blocks": dict(getattr(model, "block_dims", {"actions": model.action_dim})),
            }

        if self._is_pytorch_model:
            self._model = self._model.to(pytorch_device)
            self._model.eval()
            self._sample_actions = model.sample_actions
        else:
            # JAX model setup
            self._sample_actions = nnx_utils.module_jit(model.sample_actions)
            self._rng = rng or jax.random.key(0)

    @override
    def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:  # type: ignore[misc]
        # Make a copy since transformations may modify the inputs in place.
        inputs = jax.tree.map(lambda x: x, obs)
        ttc_request = inputs.pop("_ttc", None)
        ttc_kwargs = self._ttc_sample_kwargs(ttc_request) if ttc_request is not None else {}
        inputs = self._input_transform(inputs)
        if not self._is_pytorch_model:
            # Make a batch and convert to jax.Array.
            inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
            self._rng, sample_rng_or_pytorch_device = jax.random.split(self._rng)
        else:
            # Convert inputs to PyTorch tensors and move to correct device
            inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], inputs)
            sample_rng_or_pytorch_device = self._pytorch_device

        # Prepare kwargs for sample_actions
        sample_kwargs = dict(self._sample_kwargs)
        sample_kwargs.update(ttc_kwargs)
        if noise is not None:
            noise = torch.from_numpy(noise).to(self._pytorch_device) if self._is_pytorch_model else jnp.asarray(noise)

            if noise.ndim == 2:  # If noise is (action_horizon, action_dim), add batch dimension
                noise = noise[None, ...]  # Make it (1, action_horizon, action_dim)
            sample_kwargs["noise"] = noise

        observation = _model.Observation.from_dict(inputs)
        start_time = time.monotonic()
        outputs = {
            "state": inputs["state"],
            "actions": self._sample_actions(sample_rng_or_pytorch_device, observation, **sample_kwargs),
        }
        model_time = time.monotonic() - start_time
        if self._is_pytorch_model:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...].detach().cpu()), outputs)
        else:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)

        # Split model-space priors before physical unnormalization or output transforms.
        ttc_blocks = None
        if ttc_request is not None:
            ttc_blocks = {}
            offset = 0
            for name, width in self._metadata["ttc"]["blocks"].items():
                ttc_blocks[name] = outputs["actions"][:, offset : offset + width].copy()
                offset += width
        outputs = self._output_transform(outputs)
        if ttc_blocks is not None:
            outputs["ttc"] = {"version": 1, "space": "model_normalized", "blocks": ttc_blocks}
        outputs["policy_timing"] = {
            "infer_ms": model_time * 1000,
        }
        return outputs

    def _ttc_sample_kwargs(self, request: dict) -> dict:
        protocol = self._metadata.get("ttc", {})
        if protocol.get("version") != 1 or self._ttc is None or not self._ttc.enabled:
            raise ValueError("This policy does not support TTC requests")
        if (not isinstance(request, dict) or request.get("version") != 1
                or request.get("space") != "model_normalized"):
            raise ValueError("Invalid TTC request version or coordinate space")
        delay = request.get("delay")
        if type(delay) is not int or not 0 <= delay <= self._ttc.max_delay:
            raise ValueError("TTC delay exceeds the trained range")
        blocks = request.get("prefixes")
        expected_blocks = protocol["blocks"]
        if not isinstance(blocks, dict):
            raise ValueError("TTC prefixes must be a dictionary of model-space blocks")
        if not blocks and delay == 0:
            return {}
        if set(blocks) != set(expected_blocks):
            raise ValueError(f"TTC requires exactly these prior blocks: {tuple(expected_blocks)}")
        horizon = self._model.action_horizon
        packed = np.zeros((horizon, self._model.action_dim), dtype=np.float32)
        offset = 0
        for name, width in expected_blocks.items():
            values = np.asarray(blocks[name])
            if values.shape != (horizon, width) or not np.issubdtype(values.dtype, np.floating) or not np.isfinite(values).all():
                raise ValueError(f"TTC {name} prefix must be finite floating point with shape {(horizon, width)}")
            packed[:, offset : offset + width] = values
            offset += width
        return {"action_prefix": jnp.asarray(packed)[None], "prefix_lengths": jnp.asarray([delay], dtype=jnp.int32)}

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


class PolicyRecorder(_base_policy.BasePolicy):
    """Records the policy's behavior to disk."""

    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        self._policy = policy

        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._record_step = 0

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        results = self._policy.infer(obs)

        data = {"inputs": obs, "outputs": results}
        data = flax.traverse_util.flatten_dict(data, sep="/")

        output_path = self._record_dir / f"step_{self._record_step}"
        self._record_step += 1

        np.save(output_path, np.asarray(data))
        return results
