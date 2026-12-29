import logging

import einops
import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import beast
from openpi.models import model as _model
from openpi.models import pi0_config
from openpi.models import rtc
import openpi.models.gemma as _gemma
import openpi.models.siglip as _siglip
from openpi.shared import array_typing as at
from openpi.training import sharding

logger = logging.getLogger("openpi")


def _grouped_action_loss(
    squared_error: jax.Array,
    groups: tuple[tuple[str, int, int, float], ...] | None,
    action_loss_weight: jax.Array | None = None,
) -> jax.Array:
    total, _ = _grouped_action_loss_with_breakdown(
        squared_error, groups, action_loss_weight
    )
    return total


def _grouped_action_loss_with_breakdown(
    squared_error: jax.Array,
    groups: tuple[tuple[str, int, int, float], ...] | None,
    action_loss_weight: jax.Array | None = None,
    rotation_tolerance_supervised: jax.Array | None = None,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    def broadcast_weight(loss: jax.Array) -> jax.Array:
        weight = jnp.asarray(action_loss_weight, dtype=loss.dtype)
        while weight.ndim < loss.ndim:
            weight = weight[..., None]
        return weight

    if groups is None:
        loss = jnp.mean(squared_error, axis=-1)
        if action_loss_weight is not None:
            loss = loss * broadcast_weight(loss)
        return loss, {}

    raw_losses = {
        name: jnp.mean(squared_error[..., start:end], axis=-1) for name, start, end, _ in groups
    }
    if rotation_tolerance_supervised is not None and "rotation_tolerance" in raw_losses:
        raw_losses["rotation_tolerance"] = jnp.where(
            rotation_tolerance_supervised[..., None], raw_losses["rotation_tolerance"], 0.0
        )
    weighted_losses = {
        name: weight * raw_losses[name] for name, _, _, weight in groups
    }
    if action_loss_weight is not None and "action" in weighted_losses:
        weighted_losses["action"] *= broadcast_weight(weighted_losses["action"])
    total = sum(weighted_losses.values())
    breakdown = {
        **{f"loss/{name}": value for name, value in raw_losses.items()},
        **{f"loss_weighted/{name}": value for name, value in weighted_losses.items()},
        "loss/total": total,
    }
    if action_loss_weight is not None and "action" in raw_losses:
        weight = jnp.broadcast_to(broadcast_weight(raw_losses["action"]), raw_losses["action"].shape)
        reweighted = weight != 1
        breakdown.update({
            # Contributions use the full batch denominator, including zeros in the other group.
            "loss/action_nominal_contribution": jnp.where(reweighted, 0, raw_losses["action"]),
            "loss/action_reweighted_contribution": jnp.where(reweighted, raw_losses["action"], 0),
            "batch/action_loss_weight_mean": weight,
            "batch/reweighted_action_fraction": reweighted.astype(weight.dtype),
        })
    return total, breakdown


def _paired_rows(values):
    groups = sharding.activation_sharding_constraint(values.reshape(-1, 5, *values.shape[1:]))
    return sharding.activation_sharding_constraint(groups[:, 4])


def _pack_alignment_rows(nominal, tolerance):
    groups = sharding.activation_sharding_constraint(nominal.reshape(-1, 5, *nominal.shape[1:]))
    packed = jnp.concatenate([groups, tolerance[:, None]], axis=1)
    return sharding.activation_sharding_constraint(packed.reshape(-1, *nominal.shape[1:]))


def _unpack_alignment_rows(values):
    groups = sharding.activation_sharding_constraint(values.reshape(-1, 6, *values.shape[1:]))
    nominal = groups[:, :5].reshape(-1, *values.shape[1:])
    return sharding.activation_sharding_constraint(nominal), sharding.activation_sharding_constraint(groups[:, 5])


def _mean_valid_per_sample(loss, valid):
    per_sample = jnp.sum(jnp.where(valid, loss, 0.0), axis=-1) / jnp.maximum(valid.sum(axis=-1), 1)
    return jnp.mean(per_sample)


def make_attn_mask(input_mask, mask_ar):
    """Adapted from big_vision.

    Tokens can attend to valid inputs tokens which have a cumulative mask_ar
    smaller or equal to theirs. This way `mask_ar` bool[?B, N] can be used to
    setup several types of attention, for example:

      [[1 1 1 1 1 1]]: pure causal attention.

      [[0 0 0 1 1 1]]: prefix-lm attention. The first 3 tokens can attend between
          themselves and the last 3 tokens have a causal attention. The first
          entry could also be a 1 without changing behaviour.

      [[1 0 1 0 1 0 0 1 0 0]]: causal attention between 4 blocks. Tokens of a
          block can attend all previous blocks and all tokens on the same block.

    Args:
      input_mask: bool[B, N] true if its part of the input, false if padding.
      mask_ar: bool[?B, N] mask that's true where previous tokens cannot depend on
        it and false where it shares the same attention mask as the previous token.
    """
    mask_ar = jnp.broadcast_to(mask_ar, input_mask.shape)
    cumsum = jnp.cumsum(mask_ar, axis=1)
    attn_mask = cumsum[:, None, :] <= cumsum[:, :, None]
    valid_mask = input_mask[:, None, :] * input_mask[:, :, None]
    return jnp.logical_and(attn_mask, valid_mask)


@at.typecheck
def posemb_sincos(
    pos: at.Real[at.Array, " b"], embedding_dim: int, min_period: float, max_period: float
) -> at.Float[at.Array, "b {embedding_dim}"]:
    """Computes sine-cosine positional embedding vectors for scalar positions."""
    if embedding_dim % 2 != 0:
        raise ValueError(f"embedding_dim ({embedding_dim}) must be divisible by 2")

    fraction = jnp.linspace(0.0, 1.0, embedding_dim // 2)
    period = min_period * (max_period / min_period) ** fraction
    sinusoid_input = jnp.einsum(
        "i,j->ij",
        pos,
        1.0 / period * 2 * jnp.pi,
        precision=jax.lax.Precision.HIGHEST,
    )
    return jnp.concatenate([jnp.sin(sinusoid_input), jnp.cos(sinusoid_input)], axis=-1)


class Pi0(_model.BaseModel):
    def __init__(self, config: pi0_config.Pi0Config, rngs: nnx.Rngs):
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        self.beast = config.beast
        self.action_tokens = config.beast.tokens if config.beast else config.action_horizon
        self.pi05 = config.pi05
        self.ttc = config.ttc
        self.training_image_keys = config.training_image_keys
        self.action_loss_groups = config.action_loss_groups
        paligemma_config = _gemma.get_config(config.paligemma_variant)
        action_expert_config = _gemma.get_config(config.action_expert_variant)
        # TODO: rewrite gemma in NNX. For now, use bridge.
        llm = nnx_bridge.ToNNX(
            _gemma.Module(
                configs=[paligemma_config, action_expert_config],
                embed_dtype=config.dtype,
                adarms=config.pi05,
            )
        )
        llm.lazy_init(rngs=rngs, method="init", use_adarms=[False, True] if config.pi05 else [False, False])
        img = nnx_bridge.ToNNX(
            _siglip.Module(
                num_classes=paligemma_config.width,
                variant="So400m/14",
                pool_type="none",
                scan=True,
                dtype_mm=config.dtype,
            )
        )
        img.lazy_init(next(iter(config.fake_obs().images.values())), train=False, rngs=rngs)
        self.PaliGemma = nnx.Dict(llm=llm, img=img)
        self.action_in_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
        if config.pi05:
            self.time_mlp_in = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
            self.time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        else:
            self.state_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
            self.action_time_mlp_in = nnx.Linear(2 * action_expert_config.width, action_expert_config.width, rngs=rngs)
            self.action_time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        self.action_out_proj = nnx.Linear(action_expert_config.width, config.action_dim, rngs=rngs)

        # This attribute gets automatically set by model.train() and model.eval().
        self.deterministic = True

    @at.typecheck
    def embed_prefix(
        self, obs: _model.Observation
    ) -> tuple[at.Float[at.Array, "b s emb"], at.Bool[at.Array, "b s"], at.Bool[at.Array, " s"]]:
        input_mask = []
        ar_mask = []
        tokens = []
        # embed images
        for name in obs.images:
            image_tokens, _ = self.PaliGemma.img(obs.images[name], train=False)

            tokens.append(image_tokens)
            input_mask.append(
                einops.repeat(
                    obs.image_masks[name],
                    "b -> b s",
                    s=image_tokens.shape[1],
                )
            )
            # image tokens attend to each other
            ar_mask += [False] * image_tokens.shape[1]

        # add language (aka tokenized inputs)
        if obs.tokenized_prompt is not None:
            tokenized_inputs = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
            tokens.append(tokenized_inputs)
            input_mask.append(obs.tokenized_prompt_mask)
            # full attention between image and language inputs
            ar_mask += [False] * tokenized_inputs.shape[1]
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask

    @at.typecheck
    def embed_suffix(
        self, obs: _model.Observation, noisy_actions: _model.Actions,
        timestep: at.Float[at.Array, " b"] | at.Float[at.Array, "b ah"]
    ) -> tuple[
        at.Float[at.Array, "b s emb"],
        at.Bool[at.Array, "b s"],
        at.Bool[at.Array, " s"],
        at.Float[at.Array, "b emb"] | at.Float[at.Array, "b ah emb"] | None,
    ]:
        input_mask = []
        ar_mask = []
        tokens = []
        if not self.pi05:
            # add a single state token
            state_token = self.state_proj(obs.state)[:, None, :]
            tokens.append(state_token)
            input_mask.append(jnp.ones((obs.state.shape[0], 1), dtype=jnp.bool_))
            # image/language inputs do not attend to state or actions
            ar_mask += [True]

        action_tokens = self.action_in_proj(noisy_actions)
        # embed timestep using sine-cosine positional encoding with sensitivity in the range [0, 1]
        time_emb = posemb_sincos(
            timestep.reshape(-1), self.action_in_proj.out_features, min_period=4e-3, max_period=4.0
        ).reshape(*timestep.shape, self.action_in_proj.out_features)
        if self.pi05:
            # time MLP (for adaRMS)
            time_emb = self.time_mlp_in(time_emb)
            time_emb = nnx.swish(time_emb)
            time_emb = self.time_mlp_out(time_emb)
            time_emb = nnx.swish(time_emb)
            action_expert_tokens = action_tokens
            adarms_cond = time_emb
        else:
            # mix timestep + action information using an MLP (no adaRMS)
            time_tokens = einops.repeat(time_emb, "b emb -> b s emb", s=self.action_horizon)
            action_time_tokens = jnp.concatenate([action_tokens, time_tokens], axis=-1)
            action_time_tokens = self.action_time_mlp_in(action_time_tokens)
            action_time_tokens = nnx.swish(action_time_tokens)
            action_time_tokens = self.action_time_mlp_out(action_time_tokens)
            action_expert_tokens = action_time_tokens
            adarms_cond = None
        tokens.append(action_expert_tokens)
        input_mask.append(jnp.ones(action_expert_tokens.shape[:2], dtype=jnp.bool_))
        # image/language/state inputs do not attend to action tokens
        ar_mask += [True] + ([False] * (self.action_tokens - 1))
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask, adarms_cond

    def project_suffix(self, suffix_out):
        return self.action_out_proj(suffix_out[:, -self.action_tokens :])

    def sample_noise(self, key, shape):
        return jax.random.normal(key, shape)

    def _flow_velocity(self, observation, noisy_actions, model_time):
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, noisy_actions, model_time)
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        attn_mask = make_attn_mask(input_mask, ar_mask)
        positions = jnp.cumsum(input_mask, axis=1) - 1
        (_, suffix_out), _ = self.PaliGemma.llm(
            [prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions, adarms_cond=[None, adarms_cond]
        )
        return self.project_suffix(suffix_out)

    def _sample_flow(self, rng, shape):
        preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
        noise = self.sample_noise(noise_rng, shape)
        time = jax.random.beta(time_rng, 1.5, 1, shape[:-2]) * 0.999 + 0.001
        return preprocess_rng, noise, time

    def compute_tolerance_flow_alignment(
        self, rng, nominal, actions, tolerance, *, training_step, total_training_steps,
    ):
        if not self.pi05 or not self.ttc.enabled or (
            tolerance is not None and actions.shape[0] != 5 * tolerance.state.shape[0]
        ):
            raise ValueError("Flow alignment requires pi0.5 TTC and one pair per five nominal samples.")
        preprocess_rng, noise, time = self._sample_flow(rng, actions.shape)
        nominal = _model.preprocess_observation(
            preprocess_rng, nominal, train=True, image_keys=self.training_image_keys,
        )
        alpha = rtc.curriculum_alpha(training_step, total_training_steps, self.ttc)
        probabilities = rtc.delay_probabilities(alpha, self.ttc)
        delays = rtc.sample_delays(jax.random.fold_in(rng, 731), actions.shape[:-2], probabilities)
        noisy_actions, target, token_time, valid = rtc.flow_inputs(actions, noise, time, delays)

        if tolerance is None:
            nominal_velocity = self._flow_velocity(nominal, noisy_actions, token_time).astype(jnp.float32)
        else:
            tolerance = _model.preprocess_observation(
                jax.random.fold_in(rng, 732), tolerance, train=True, image_keys=self.training_image_keys,
            )
            packed_velocity = self._flow_velocity(
                jax.tree.map(_pack_alignment_rows, nominal, tolerance),
                _pack_alignment_rows(noisy_actions, _paired_rows(noisy_actions)),
                _pack_alignment_rows(token_time, _paired_rows(token_time)),
            ).astype(jnp.float32)
            nominal_velocity, tolerance_velocity = _unpack_alignment_rows(packed_velocity)
        fm, fm_groups = _grouped_action_loss_with_breakdown(
            jnp.square(nominal_velocity - target), self.action_loss_groups,
        )
        fm_loss = _mean_valid_per_sample(fm, valid)
        info = {
            **{name: _mean_valid_per_sample(value, valid) for name, value in fm_groups.items()},
            "ttc/alpha": alpha,
            "ttc/delay_mean": jnp.mean(delays.astype(jnp.float32)),
            **{f"ttc/delay_{delay}_fraction": jnp.mean((delays == delay).astype(jnp.float32))
               for delay in range(len(self.ttc.target_delay_probabilities))},
        }
        if tolerance is None:
            return (fm_loss, None), info
        anchor = _paired_rows(jax.lax.stop_gradient(nominal_velocity))
        consistency, cons_groups = _grouped_action_loss_with_breakdown(
            jnp.square(tolerance_velocity - anchor), self.action_loss_groups,
        )
        paired_valid = _paired_rows(valid)
        info.update({f"consistency/{name}": _mean_valid_per_sample(value, paired_valid)
                     for name, value in cons_groups.items()})
        return (fm_loss, _mean_valid_per_sample(consistency, paired_valid)), info

    @override
    def compute_loss(
        self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *, train: bool = False,
        training_step: at.Int[at.Array, ""] | int | None = None, total_training_steps: int | None = None
    ) -> at.Float[at.Array, "*b ah"]:
        loss, _ = self.compute_loss_with_breakdown(
            rng, observation, actions, train=train,
            training_step=training_step, total_training_steps=total_training_steps
        )
        return loss

    def compute_loss_with_breakdown(
        self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *, train: bool = False,
        training_step: at.Int[at.Array, ""] | int | None = None, total_training_steps: int | None = None,
        ttc_static_zero_delay: bool = False,
    ) -> tuple[at.Float[at.Array, "*b ah"], dict[str, at.Array]]:
        if self.beast is not None:
            if actions.shape[-2:] != (self.action_horizon, self.action_dim):
                raise ValueError("BEAST expects the full padded action horizon")
            actions = beast.encode(self.beast, actions, observation.beast_previous)
        preprocess_rng, noise, time = self._sample_flow(rng, actions.shape)
        observation = _model.preprocess_observation(
            preprocess_rng, observation, train=train,
            image_keys=self.training_image_keys if train else None,
        )

        batch_shape = actions.shape[:-2]
        time_expanded = time[..., None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        def losses(noisy_actions, model_time):
            squared_error = jnp.square(self._flow_velocity(observation, noisy_actions, model_time) - u_t)
            return _grouped_action_loss_with_breakdown(
                squared_error, self.action_loss_groups, observation.action_loss_weight,
                observation.rotation_tolerance_supervised,
            )

        if not self.ttc.enabled:
            return losses(x_t, time)
        if train and (training_step is None or total_training_steps is None or total_training_steps <= 0):
            raise ValueError("TTC training requires training_step and positive total_training_steps")
        if ttc_static_zero_delay:
            if not train:
                raise ValueError("Static zero-delay TTC is only valid in a training phase known to have zero delay.")
            # A dynamic cond would still compile the full per-token TTC branch
            # and reserve its buffers, even though this phase never executes it.
            loss, breakdown = losses(x_t, time)
            breakdown.update({
                "ttc/alpha": jnp.asarray(0.0),
                "ttc/delay_mean": jnp.asarray(0.0),
                **{f"ttc/delay_{d}_fraction": jnp.asarray(float(d == 0))
                   for d in range(len(self.ttc.target_delay_probabilities))},
            })
            return loss, breakdown
        # Validation uses the target distribution, independent of curriculum progress.
        alpha = rtc.curriculum_alpha(training_step, total_training_steps, self.ttc) if train else jnp.asarray(1.0)
        probabilities = rtc.delay_probabilities(alpha, self.ttc)
        # Preserve the three existing RNG streams, including during ordinary warmup.
        delays = rtc.sample_delays(jax.random.fold_in(rng, 731), batch_shape, probabilities)
        conditioned_x, _, token_time, valid = rtc.flow_inputs(actions, noise, time, delays)

        def conditioned_loss():
            loss, breakdown = losses(conditioned_x, token_time)
            return rtc.mask_loss(loss, valid), {
                name: rtc.mask_loss(value, valid) if name.startswith("loss") else value
                for name, value in breakdown.items()
            }

        loss, breakdown = jax.lax.cond(alpha > 0, conditioned_loss, lambda: losses(x_t, time))
        breakdown.update({
            "ttc/alpha": alpha,
            "ttc/delay_mean": jnp.mean(delays.astype(jnp.float32)),
            **{f"ttc/delay_{d}_fraction": jnp.mean((delays == d).astype(jnp.float32))
               for d in range(len(self.ttc.target_delay_probabilities))},
        })
        return loss, breakdown

    @override
    def sample_actions(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        num_steps: int | at.Int[at.Array, ""] = 10,
        noise: at.Float[at.Array, "b ah ad"] | None = None,
        action_prefix: at.Float[at.Array, "b ah ad"] | None = None,
        prefix_lengths: at.Int[at.Array, " b"] | None = None,
    ) -> _model.Actions:
        if (action_prefix is None) != (prefix_lengths is None):
            raise ValueError("action_prefix and prefix_lengths must be supplied together")
        if action_prefix is not None and not self.ttc.enabled:
            raise ValueError("Action-prefix sampling requires a TTC-enabled pi05 checkpoint")
        observation = _model.preprocess_observation(None, observation, train=False)
        # note that we use the convention more common in diffusion literature, where t=1 is noise and t=0 is the target
        # distribution. yes, this is the opposite of the pi0 paper, and I'm sorry.
        dt = -1.0 / num_steps
        batch_size = observation.state.shape[0]
        if noise is None:
            noise = self.sample_noise(rng, (batch_size, self.action_tokens, self.action_dim))
        elif self.beast is not None:
            if noise.shape == (batch_size, self.action_horizon, self.action_dim):
                noise = noise[:, : self.action_tokens]
            elif noise.shape != (batch_size, self.action_tokens, self.action_dim):
                raise ValueError("BEAST noise must have K or H rows and action_dim columns")

        condition = None
        if action_prefix is not None:
            if action_prefix.shape != noise.shape or prefix_lengths.shape != (batch_size,):
                raise ValueError("TTC prefix must match noise [B,H,D] and lengths [B]")
            condition = rtc.PrefixCondition(action_prefix, prefix_lengths)
            noise = condition.clamp(noise)

        # first fill KV cache with a forward pass of the prefix
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

        def step(carry):
            x_t, time = carry
            model_time = jnp.broadcast_to(time, batch_size)
            if condition is not None:
                model_time = jnp.where(condition.mask(), 0.0, model_time[:, None])
                x_t = condition.clamp(x_t)
            suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
                observation, x_t, model_time
            )
            # `suffix_attn_mask` is shape (b, suffix_len, suffix_len) indicating how the suffix tokens can attend to each
            # other
            suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
            # `prefix_attn_mask` is shape (b, suffix_len, prefix_len) indicating how the suffix tokens can attend to the
            # prefix tokens
            prefix_attn_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
            # `combined_mask` is shape (b, suffix_len, prefix_len + suffix_len) indicating how the suffix tokens (which
            # generate the queries) can attend to the full prefix + suffix sequence (which generates the keys and values)
            full_attn_mask = jnp.concatenate([prefix_attn_mask, suffix_attn_mask], axis=-1)
            assert full_attn_mask.shape == (
                batch_size,
                suffix_tokens.shape[1],
                prefix_tokens.shape[1] + suffix_tokens.shape[1],
            )
            # `positions` is shape (b, suffix_len) indicating the positions of the suffix tokens
            positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1

            (prefix_out, suffix_out), _ = self.PaliGemma.llm(
                [None, suffix_tokens],
                mask=full_attn_mask,
                positions=positions,
                kv_cache=kv_cache,
                adarms_cond=[None, adarms_cond],
            )
            assert prefix_out is None
            v_t = self.project_suffix(suffix_out)

            next_x = x_t + dt * v_t
            if condition is not None:
                next_x = condition.clamp(next_x)
            return next_x, time + dt

        def cond(carry):
            x_t, time = carry
            # robust to floating-point error
            return time >= -dt / 2

        x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
        if self.beast is not None:
            return beast.decode(self.beast, x_0, self.action_horizon, observation.beast_previous)
        return x_0
