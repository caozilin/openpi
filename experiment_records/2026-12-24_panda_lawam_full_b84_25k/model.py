import os
import torch
from starVLA.model.framework import build_framework
from starVLA.model.framework.share_tools import dict_to_namespace, read_mode_config
from starVLA.training.trainer_utils.trainer_tools import apply_training_freeze_policy


def load_base():
    path = os.environ["CKPT"]
    cfg, _ = read_mode_config(path)
    f = cfg["framework"]
    assert f["name"] == "LatentWorldVLAIndependent"
    f["name"] = "LaWAM"
    f["action_model"]["flow_cfg"]["horizon_sec"] = 0.8
    cfg["datasets"]["vla_data"]["sec_chunk"] = 0.8
    cfg["trainer"]["pretrained_checkpoint"] = None
    cfg = dict_to_namespace(cfg)
    model = apply_training_freeze_policy(build_framework(cfg), cfg)
    weights = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    assert len(weights) == 1419 and all(k.startswith("policy_backend.") for k in weights)
    assert model.policy_action_head is model.policy_backend.flow
    model.policy_backend.load_state_dict({k.removeprefix("policy_backend."): v for k,v in weights.items()}, strict=True)
    print("Strict restore", len(weights), path, flush=True)
    backend = model.policy_backend
    assert backend.flow.config.horizon_sec == .8 and not backend.flow.config.use_state
    backend.vlm.bfloat16()
    backend.lam.float()
    backend.flow.float()
    return model.cuda()
