import numpy as np
from openpi.models import model
from openpi.policies.libero_policy import LiberoInputs, make_libero_example
from openpi.training import config


def test_main_only_training_and_inference_adapter():
    cfg = config.get_config('pi05_libero_nominal_singleview_7gpu_bs84')
    adapter = cfg.data.create(cfg.assets_dirs, cfg.model).data_transforms.inputs[0]
    raw = make_libero_example()
    raw.pop('observation/wrist_image')
    for training in (False, True):
        data = dict(raw)
        if training:
            data['actions'] = np.ones((16, 7), np.float32)
        result = adapter(data)
        assert set(result['image']) == {'base_0_rgb'}
        assert set(result['image_mask']) == {'base_0_rgb'}
        np.testing.assert_array_equal(result['image']['base_0_rgb'], raw['observation/image'])
    assert cfg.model.training_image_keys == ('base_0_rgb',)
    assert not cfg.model.ttc.enabled and not cfg.model.tolerance_tokens


def test_default_two_views_unchanged():
    raw = make_libero_example()
    result = LiberoInputs(model.ModelType.PI05)(raw)
    assert set(result['image']) == {'base_0_rgb', 'left_wrist_0_rgb'}
    np.testing.assert_array_equal(result['image']['left_wrist_0_rgb'], raw['observation/wrist_image'])


def test_single_view_inference_preprocessing():
    import jax
    from openpi.shared import image_tools
    keys = ("base_0_rgb",)
    assert image_tools.pi0_image_keys(keys, keys) == keys
    images = {"base_0_rgb": np.zeros((1,224,224,3),np.float32)}
    observation = model.Observation(images=images,image_masks={"base_0_rgb":np.ones(1,bool)},state=np.zeros((1,32),np.float32))
    processed = model.preprocess_observation(None,observation,train=False)
    assert tuple(processed.images)==keys
    dual=("base_0_rgb","left_wrist_0_rgb")
    assert image_tools.pi0_image_keys(dual,dual)==dual
