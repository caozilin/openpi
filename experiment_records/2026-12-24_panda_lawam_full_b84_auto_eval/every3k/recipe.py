"""Full-parameter Panda Action7 run settings. Steps are one-based optimizer updates."""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def build():
    import yaml

    prior = HERE.parent / "2026-12-23_panda_lawam_action7_6733_lr25k"
    previous = json.loads((prior / "config.json").read_text())
    official = HERE.parent / "2026-12-24_panda_lawam_full_bs/v2/train_libero.yaml"
    source = yaml.safe_load(official.read_text())
    t = source["trainer"]
    ref = 8 * source["datasets"]["vla_data"]["per_device_batch_size"] * t["gradient_accumulation_steps"]
    assert ref == 256 and t["max_train_steps"] == 25000
    keep = ("model", "dataset", "base_revision", "seed", "sampler_seed", "max_steps", "horizon",
            "fps", "horizon_sec", "views", "input_size", "use_state", "training_time_rtc", "output_tolerance",
            "action_dim", "projection_dim", "channel_weights", "action_target", "active_fields",
            "nominal_percent", "tolerance_percent", "future_prediction", "perceptual_weight",
            "distill_weight", "save_every", "monitor")
    c = {k: previous[k] for k in keep}
    c.update(batch_per_gpu=12, gpus=7, accumulation=1, fsdp_devices=7, sharding="FULL_SHARD",
             use_orig_params=True, freeze=t["freeze"], precision={"vlm": "bfloat16", "flow": "float32", "lam": "float32"},
             trainable_parameters=1747206144, tracker="swanlab", finetune="full")
    c["global_batch"] = c["gpus"] * c["batch_per_gpu"] * c["accumulation"]
    k = c["global_batch"] / ref
    scale = math.sqrt(k)
    c["scaling"] = dict(reference_batch=ref, ratio=k, lr_factor=scale, rule="Adam square root")
    c["warmup"] = t["num_warmup_steps"]
    c["scheduler"] = t["lr_scheduler_type"]
    c["lr"] = t["learning_rate"]["base"] * scale
    c["min_lr"] = t["scheduler_specific_kwargs"]["min_lr"] * scale
    for name in ("vlm", "action_model", "world_model"):
        assert t["learning_rate"][name]["lr"] == t["learning_rate"]["base"]
    c["gradient_clipping"] = t["gradient_clipping"]
    opt = t["optimizer"]
    c["adamw"] = dict(betas=[round(1-k*(1-b), 12) for b in opt["betas"]], eps=opt["eps"]/scale,
                      weight_decay=opt["weight_decay"], foreach=False)
    c["checkpoints"] = sorted(set(range(c["save_every"], c["max_steps"]+1, c["save_every"])) | {c["max_steps"]})
    return c


def load():
    return json.loads((HERE / "config.json").read_text())


def lr_at(c, step):
    if not 1 <= step <= c["max_steps"]:
        raise ValueError(step)
    if step <= c["warmup"]:
        return c["lr"] * (step / c["warmup"])
    progress = (step-c["warmup"]) / (c["max_steps"]-c["warmup"])
    return c["min_lr"] + (c["lr"]-c["min_lr"]) * (1+math.cos(math.pi*progress)) / 2


def make_optimizer(parameters, c):
    import torch

    options = dict(c["adamw"])
    options["betas"] = tuple(options["betas"])
    return torch.optim.AdamW((p for p in parameters if p.requires_grad), lr=lr_at(c, 1), **options)


def set_step(optimizer, c, step):
    lr = lr_at(c, step)
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
