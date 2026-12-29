"""Apply after loading the LaWAM pretrain checkpoint, before DDP and optimizer creation."""
import math

import torch
from torch import nn
from torch.nn.utils import parametrize


class LowRankWeight(nn.Module):
    """Parametrize the actual weight read by nn.MultiheadAttention or Linear."""

    def __init__(self, weight, rank, alpha):
        super().__init__()
        out_features, in_features = weight.shape
        self.scale = alpha / rank
        self.A = nn.Parameter(torch.empty(rank, in_features, device=weight.device))
        self.B = nn.Parameter(torch.zeros(out_features, rank, device=weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, weight):
        return weight + (self.scale * (self.B @ self.A)).to(weight.dtype)


class ActionChannels(nn.Module):
    """Train only the 7 active channels of the Franka embodiment."""

    def __init__(self, weight, axis, embodiment):
        super().__init__()
        self.index = [slice(None)] * weight.ndim
        self.index[0] = embodiment
        self.index[axis] = slice(7)
        self.index = tuple(self.index)
        self.delta = nn.Parameter(torch.zeros_like(weight[self.index], dtype=torch.float32))

    def forward(self, weight):
        result = weight.clone()
        result[self.index] += self.delta.to(weight.dtype)
        return result


def configure_action7(model, *, rank=16, alpha=32, embodiment=25):
    backend = model.policy_backend
    cfg = backend.model_cfg
    if not (cfg.future_prediction and cfg.enable_loss_distill and cfg.detach_future_feature
            and not cfg.flow_only_mode and cfg.flow_cfg.action_dim == 32):
        raise ValueError("Expected the LaWAM future-prediction configuration")
    if any(parametrize.is_parametrized(module) for module in model.modules()):
        raise ValueError("Configure adapters only once")
    model.requires_grad_(False)
    groups = {"flow": [], "decoder": [], "qformer": [], "channels": []}

    def adapt(module, name, group):
        adapter = LowRankWeight(getattr(module, name), rank, alpha)
        parametrize.register_parametrization(module, name, adapter)
        groups[group].extend(adapter.parameters())

    layers = backend.vlm.model.language_model.layers
    assert len(layers) == 16
    groups["vlm"] = []
    for layer in layers[-4:]:
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            adapt(getattr(layer.self_attn, name), "weight", "vlm")

    blocks = backend.flow.DiT.transformer_blocks
    if len(blocks) != 16:
        raise ValueError("Expected 16 AlternateVLDiT blocks")
    for block in blocks:
        attention = block.attn1
        for projection in (attention.to_q, attention.to_k, attention.to_v, attention.to_out[0]):
            adapt(projection, "weight", "flow")

    for layer in backend.lam.decoder.dec_layers:
        adapt(layer.attn, "in_proj_weight", "decoder")
        adapt(layer.attn.out_proj, "weight", "decoder")

    backend.vlm_to_lam.float().requires_grad_(True)
    groups["qformer"] = list(backend.vlm_to_lam.parameters())
    encoder = backend.flow.action_encoder.W1
    decoder = backend.flow.action_decoder.layer2
    for module, name, axis in [(encoder, "W", 1), (decoder, "W", 2), (decoder, "b", 1)]:
        adapter = ActionChannels(getattr(module, name), axis, embodiment)
        parametrize.register_parametrization(module, name, adapter)
        groups["channels"].append(adapter.delta)
    model.train()
    backend.vlm.eval()
    return groups


def make_optimizer(groups, config):
    rates = dict(vlm=config["vlm_lr"], flow=config["lr"], decoder=config["decoder_lr"],
                 qformer=config["qformer_lr"], channels=config["channel_lr"])
    assert set(groups) == set(rates)
    return torch.optim.AdamW(
        [{"params": params, "lr": rates[name], "name": name} for name, params in groups.items()],
        betas=(0.9, 0.95), weight_decay=1e-8, foreach=False,
    )


def check_action7_batch(batch, embodiment=25):
    mask = batch["actions_mask"]
    if not (batch["embodiment_id"] == embodiment).all():
        raise ValueError("Unexpected embodiment")
    if mask.shape[-1] != 32 or mask[..., 7:].any() or not mask[..., :7].all(-1).eq(mask.any(-1)).all():
        raise ValueError("Expected exactly 7 equally supervised channels per valid timestep")
    if not mask.any(-1).any(-1).all():
        raise ValueError("Empty action window")
