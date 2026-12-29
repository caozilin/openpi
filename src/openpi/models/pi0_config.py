import dataclasses
from typing import TYPE_CHECKING

import flax.nnx as nnx
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import beast as _beast
from openpi.models import model as _model
from openpi.models import rtc
import openpi.models.gemma as _gemma
from openpi.shared import array_typing as at
import openpi.shared.nnx_utils as nnx_utils

if TYPE_CHECKING:
    from openpi.models.pi0 import Pi0


@dataclasses.dataclass(frozen=True)
class Pi0Config(_model.BaseModelConfig):
    dtype: str = "bfloat16"
    paligemma_variant: _gemma.Variant = "gemma_2b"
    action_expert_variant: _gemma.Variant = "gemma_300m"

    # Set the model specific defaults.
    action_dim: int = 32
    action_horizon: int = 50
    max_token_len: int = None  # type: ignore
    # Pi05 has two differences from Pi0:
    # - the state input is part of the discrete language tokens rather than a continuous input that is part of the suffix
    # - the action expert uses adaRMSNorm to inject the flow matching timestep
    pi05: bool = False
    # This config option is not used directly by the model, but it is read by the ModelTransformFactory.
    discrete_state_input: bool = None  # type: ignore
    # Optional weighted groups over the action dimension. Each entry is
    # (name, start, end, weight); dimensions outside all groups do not
    # contribute to the flow-matching loss. This changes supervision only, not
    # model shapes. Names are also used for per-group training metrics.
    action_loss_groups: tuple[tuple[str, int, int, float], ...] | None = None
    # Use two H-token blocks for joint13 actions and six directional rotation tolerances (JAX pi05).
    tolerance_tokens: bool = False
    ttc: rtc.TTCConfig = dataclasses.field(default_factory=rtc.TTCConfig)
    # By default, use the camera slots supplied by the input adapter. Override
    # this only if the dataset guarantees that excluded slots are always masked.
    training_image_keys: tuple[str, ...] | None = None

    beast: _beast.BeastConfig | None = None

    def __post_init__(self):
        if self.beast is not None:
            self.beast.validate(self.action_horizon)
            if (not self.pi05 or self.ttc.enabled or self.tolerance_tokens or self.action_dim != 32
                    or self.action_loss_groups != (("action", 0, 7, 1.0),)):
                raise ValueError("BEAST requires JAX pi05 with LIBERO action7 supervision and no TTC")

        if self.training_image_keys is not None and (
            not self.training_image_keys
            or len(set(self.training_image_keys)) != len(self.training_image_keys)
            or any(key not in _model.IMAGE_KEYS for key in self.training_image_keys)
        ):
            raise ValueError("training_image_keys must select distinct, known camera slots")
        if self.tolerance_tokens:
            layout = {(name, start, end) for name, start, end, _ in self.action_loss_groups or ()}
            if not self.pi05 or self.action_dim != 32 or layout != {("action", 0, 7), ("rotation_tolerance", 7, 13)}:
                raise ValueError("Tolerance tokens require JAX pi05 and the 32-D TaskTol action7 + rotation_tolerance6 layout")
        if self.ttc.enabled and (not self.pi05 or self.ttc.max_delay >= self.action_horizon):
            raise ValueError("TTC requires pi05=True and max target delay < action_horizon")
        if self.max_token_len is None:
            object.__setattr__(self, "max_token_len", 200 if self.pi05 else 48)
        if self.discrete_state_input is None:
            object.__setattr__(self, "discrete_state_input", self.pi05)
        if self.action_loss_groups is not None:
            if not self.action_loss_groups:
                raise ValueError("action_loss_groups must be non-empty when provided")
            covered: set[int] = set()
            names: set[str] = set()
            for name, start, end, weight in self.action_loss_groups:
                if not name or name in names:
                    raise ValueError("Action loss group names must be non-empty and unique")
                names.add(name)
                if not 0 <= start < end <= self.action_dim:
                    raise ValueError(f"Invalid action loss group [{start}, {end}) for action_dim={self.action_dim}")
                if weight < 0:
                    raise ValueError("Action loss group weights must be non-negative")
                indices = set(range(start, end))
                if covered & indices:
                    raise ValueError("Action loss groups must not overlap")
                covered |= indices

    @property
    @override
    def model_type(self) -> _model.ModelType:
        if self.pi05:
            return _model.ModelType.PI05
        return _model.ModelType.PI0

    @override
    def create(self, rng: at.KeyArrayLike) -> "Pi0":
        from openpi.models.pi0 import Pi0

        if self.tolerance_tokens:
            from openpi.models.tasktol import Pi05ToleranceTokens

            return Pi05ToleranceTokens(self, rngs=nnx.Rngs(rng))
        return Pi0(self, rngs=nnx.Rngs(rng))

    @override
    def inputs_spec(self, *, batch_size: int = 1) -> tuple[_model.Observation, _model.Actions]:
        image_spec = jax.ShapeDtypeStruct([batch_size, *_model.IMAGE_RESOLUTION, 3], jnp.float32)
        image_mask_spec = jax.ShapeDtypeStruct([batch_size], jnp.bool_)

        with at.disable_typechecking():
            observation_spec = _model.Observation(
                images={
                    "base_0_rgb": image_spec,
                    "left_wrist_0_rgb": image_spec,
                    "right_wrist_0_rgb": image_spec,
                },
                image_masks={
                    "base_0_rgb": image_mask_spec,
                    "left_wrist_0_rgb": image_mask_spec,
                    "right_wrist_0_rgb": image_mask_spec,
                },
                beast_previous=jax.ShapeDtypeStruct([batch_size, 6], jnp.float32)
                if self.beast and self.beast.anchor else None,
                state=jax.ShapeDtypeStruct([batch_size, self.action_dim], jnp.float32),
                tokenized_prompt=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32),
                tokenized_prompt_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], bool),
            )
        action_spec = jax.ShapeDtypeStruct([batch_size, self.action_horizon, self.action_dim], jnp.float32)

        return observation_spec, action_spec

    def get_freeze_filter(self) -> nnx.filterlib.Filter:
        """Returns the freeze filter based on the model config."""
        filters = []
        has_lora = False
        gemma_params_filter = nnx_utils.PathRegex(".*llm.*")
        action_expert_params_filter = nnx_utils.PathRegex(".*llm.*_1.*")
        if "lora" in self.paligemma_variant:
            filters.append(
                gemma_params_filter,
            )
            if "lora" not in self.action_expert_variant:
                # If only freeze gemma params, exclude action expert params.
                filters.append(
                    nnx.Not(action_expert_params_filter),
                )
            has_lora = True
        elif "lora" in self.action_expert_variant:
            filters.append(
                action_expert_params_filter,
            )
            has_lora = True

        if has_lora:
            # If any lora is used, exclude all lora params.
            filters.append(
                nnx.Not(nnx_utils.PathRegex(".*lora.*")),
            )
        if not filters:
            return nnx.Nothing
        return nnx.All(*filters)
