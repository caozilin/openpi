from openpi_client import action_chunk_broker
import pytest

from openpi.models import model as _model
from openpi.policies import aloha_policy
from openpi.policies import libero_policy
from openpi.policies import policy_config as _policy_config
from openpi.training import config as _config


@pytest.mark.parametrize("model_type", list(_model.ModelType))
def test_libero_camera_adapter(model_type):
    inputs = libero_policy.LiberoInputs(model_type)(libero_policy.make_libero_example())
    expected = _model.IMAGE_KEYS if model_type == _model.ModelType.PI0_FAST else _model.IMAGE_KEYS[:-1]
    assert tuple(inputs["image"]) == tuple(inputs["image_mask"]) == expected
    assert all(inputs["image_mask"].values())


@pytest.mark.manual
def test_infer():
    config = _config.get_config("pi0_aloha_sim")
    policy = _policy_config.create_trained_policy(config, "gs://openpi-assets/checkpoints/pi0_aloha_sim")

    example = aloha_policy.make_aloha_example()
    result = policy.infer(example)

    assert result["actions"].shape == (config.model.action_horizon, 14)


@pytest.mark.manual
def test_broker():
    config = _config.get_config("pi0_aloha_sim")
    policy = _policy_config.create_trained_policy(config, "gs://openpi-assets/checkpoints/pi0_aloha_sim")

    broker = action_chunk_broker.ActionChunkBroker(
        policy,
        # Only execute the first half of the chunk.
        action_horizon=config.model.action_horizon // 2,
    )

    example = aloha_policy.make_aloha_example()
    for _ in range(config.model.action_horizon):
        outputs = broker.infer(example)
        assert outputs["actions"].shape == (14,)
