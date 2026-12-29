import dataclasses
import json

import datasets
import jax
import numpy as np
import pyarrow as pa
import pytest

from openpi.models import pi0_config
from openpi.training import config as _config
from openpi.training import data_loader as _data_loader


def test_find_arrow_cache_entry_requires_complete_train_shards(tmp_path):
    cache_entry = tmp_path / "parquet" / "default-fingerprint" / "0.0.0" / "builder-fingerprint"
    cache_entry.mkdir(parents=True)
    (cache_entry / "dataset_info.json").write_text(
        json.dumps({"splits": {"train": {"num_examples": 3, "num_shards": 2}}}), encoding="utf-8"
    )
    (cache_entry / "parquet-train-00000-of-00002.arrow").touch()
    (cache_entry / "cache-transform.arrow").touch()

    with pytest.raises(FileNotFoundError):
        _data_loader._find_arrow_cache_entry(tmp_path, expected_num_rows=3)

    (cache_entry / "parquet-train-00001-of-00002.arrow").touch()
    found_entry, shards = _data_loader._find_arrow_cache_entry(tmp_path, expected_num_rows=3)

    assert found_entry == cache_entry
    assert [path.name for path in shards] == [
        "parquet-train-00000-of-00002.arrow",
        "parquet-train-00001-of-00002.arrow",
    ]


def test_arrow_shards_are_loaded_in_dataset_order(tmp_path):
    cache_entry = tmp_path / "cache_entry"
    cache_entry.mkdir()
    for shard_index, value in [(1, 20), (0, 10)]:
        path = cache_entry / f"parquet-train-{shard_index:05d}-of-00002.arrow"
        with pa.OSFile(str(path), "wb") as sink:
            with pa.ipc.new_stream(sink, pa.table({"value": [value]}).schema) as writer:
                writer.write_table(pa.table({"value": [value]}))
    (cache_entry / "dataset_info.json").write_text(
        json.dumps({"splits": {"train": {"num_examples": 2, "num_shards": 2}}}), encoding="utf-8"
    )

    _, paths = _data_loader._find_arrow_cache_entry(cache_entry, expected_num_rows=2)
    dataset = datasets.concatenate_datasets([datasets.Dataset.from_file(str(path)) for path in paths])

    assert dataset["value"] == [10, 20]


def test_torch_data_loader():
    config = pi0_config.Pi0Config(action_dim=24, action_horizon=50, max_token_len=48)
    dataset = _data_loader.FakeDataset(config, 16)

    loader = _data_loader.TorchDataLoader(
        dataset,
        local_batch_size=4,
        num_batches=2,
    )
    batches = list(loader)

    assert len(batches) == 2
    for batch in batches:
        assert all(x.shape[0] == 4 for x in jax.tree.leaves(batch))


def test_tolerance_balanced_sampler_draws_equal_classes_per_batch():
    sampler = _data_loader._ToleranceBalancedBatchSampler(  # noqa: SLF001
        nominal=np.arange(10), tolerance=np.arange(10, 16), batch_size=4, shuffle=True, seed=7
    )

    batches = list(sampler)

    assert len(batches) == 4
    for batch in batches:
        assert len(batch) == 4
        assert sum(index < 10 for index in batch) == 2
        assert sum(index >= 10 for index in batch) == 2


def test_tolerance_sampler_67_33_preserves_fraction_across_epochs():
    def make_sampler(start_step):
        return _data_loader._ToleranceBalancedBatchSampler(  # noqa: SLF001
            [0], [1], 96, shuffle=True, seed=42, tolerance_sample_percent=33, start_step=start_step
        )

    sampler = make_sampler(0)
    counts = [sum(next(iter(sampler))) for _ in range(25)]
    assert counts.count(32) == 17 and counts.count(31) == 8
    assert sum(counts) == 792
    assert sum(next(iter(make_sampler(1)))) == counts[1] == 31


@pytest.mark.parametrize("percent", [0, 100, 33.5])
def test_tolerance_sampler_invalid_ratio(percent):
    config = _config.get_config("pi05_panda_joint13_balanced_dp2_bs96")
    with pytest.raises(ValueError, match="tolerance_sample_percent"):
        dataclasses.replace(config, tolerance_sample_percent=percent)


def test_tolerance_trajectory_indices_reads_lerobot_labels():
    class FakeHFDataset:
        def with_format(self, _format, *, columns):
            assert columns == ["trajectory_is_tolerance"]
            return self

        def __getitem__(self, key):
            if key != "trajectory_is_tolerance":
                raise KeyError(key)
            return [0, 1, 0, 1, 1]

    class FakeDataset:
        hf_dataset = FakeHFDataset()

        def __len__(self):
            return 5

    nominal, tolerance = _data_loader._tolerance_trajectory_indices(FakeDataset())  # noqa: SLF001

    np.testing.assert_array_equal(nominal, [0, 2])
    np.testing.assert_array_equal(tolerance, [1, 3, 4])


def test_libero_balanced_tolerance_token_config_uses_single_batch_loss():
    config = _config.get_config("pi05_libero_taskmix20_tolerance_tokens_balanced")
    existing_config = _config.get_config("pi05_libero_taskmix20_tolerance_tokens")

    assert config.model.tolerance_tokens
    assert config.tolerance_balanced_sampling
    assert not config.tolerance_flow_alignment
    assert config.data.tolerance_trajectory_action_loss_weight == 1.0
    assert config.fsdp_devices == 1
    assert config.batch_size == 72
    assert existing_config.data.tolerance_trajectory_action_loss_weight == 4.0
    assert not existing_config.tolerance_balanced_sampling


def test_torch_data_loader_infinite():
    config = pi0_config.Pi0Config(action_dim=24, action_horizon=50, max_token_len=48)
    dataset = _data_loader.FakeDataset(config, 4)

    loader = _data_loader.TorchDataLoader(dataset, local_batch_size=4)
    data_iter = iter(loader)

    for _ in range(10):
        _ = next(data_iter)


def test_torch_data_loader_finite_validation_batches():
    config = pi0_config.Pi0Config(action_dim=24, action_horizon=50, max_token_len=48)
    dataset = _data_loader.FakeDataset(config, 10)
    loader = _data_loader.TorchDataLoader(
        dataset,
        local_batch_size=4,
        num_batches=16,
        repeat=False,
        framework="pytorch",
    )

    first_pass = list(loader)
    second_pass = list(loader)
    assert len(first_pass) == len(second_pass) == 2
    for first, second in zip(first_pass, second_pass, strict=True):
        assert (first["actions"] == second["actions"]).all()


def test_torch_data_loader_parallel():
    config = pi0_config.Pi0Config(action_dim=24, action_horizon=50, max_token_len=48)
    dataset = _data_loader.FakeDataset(config, 10)

    loader = _data_loader.TorchDataLoader(dataset, local_batch_size=4, num_batches=2, num_workers=2)
    batches = list(loader)

    assert len(batches) == 2

    for batch in batches:
        assert all(x.shape[0] == 4 for x in jax.tree.leaves(batch))


def test_with_fake_dataset():
    config = _config.get_config("debug")

    loader = _data_loader.create_data_loader(config, skip_norm_stats=True, num_batches=2)
    batches = list(loader)

    assert len(batches) == 2

    for batch in batches:
        assert all(x.shape[0] == config.batch_size for x in jax.tree.leaves(batch))

    for _, actions in batches:
        assert actions.shape == (config.batch_size, config.model.action_horizon, config.model.action_dim)


def test_create_torch_dataset_uses_explicit_dataset_and_cache_paths(monkeypatch, tmp_path):
    dataset_root = tmp_path / "lerobot" / "owner" / "dataset"
    dataset_root.mkdir(parents=True)
    cache_dir = tmp_path / "datasets_cache"
    cache_dir.mkdir()
    calls = {}

    class FakeMetadata:
        fps = 20

        def __init__(self, repo_id, *, root=None):
            calls["metadata"] = (repo_id, root)

    class FakeLeRobotDataset:
        def __init__(self, repo_id, *, root=None, delta_timestamps=None):
            calls["dataset"] = (repo_id, root, delta_timestamps)

    monkeypatch.setattr(_data_loader.lerobot_dataset, "LeRobotDatasetMetadata", FakeMetadata)
    monkeypatch.setattr(_data_loader.lerobot_dataset, "LeRobotDataset", FakeLeRobotDataset)
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", datasets.config.HF_DATASETS_CACHE)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(datasets.config.HF_DATASETS_CACHE))

    data_config = _config.DataConfig(
        repo_id="owner/dataset",
        lerobot_dataset_root=str(dataset_root),
        hf_datasets_cache_dir=str(cache_dir),
        action_sequence_keys=("actions",),
    )
    model_config = pi0_config.Pi0Config(action_dim=7, action_horizon=3, max_token_len=48)
    _data_loader.create_torch_dataset(data_config, action_horizon=3, model_config=model_config)

    resolved_root = dataset_root.resolve()
    assert calls["metadata"] == ("owner/dataset", resolved_root)
    assert calls["dataset"] == (
        "owner/dataset",
        resolved_root,
        {"actions": [0.0, 0.05, 0.1]},
    )
    assert str(cache_dir.resolve()) == datasets.config.HF_DATASETS_CACHE
    assert cache_dir.is_dir()


def test_create_torch_dataset_can_use_arrow_cache_without_source_parquet(monkeypatch, tmp_path):
    dataset_root = tmp_path / "lerobot" / "owner" / "dataset"
    (dataset_root / "meta").mkdir(parents=True)
    arrow_cache_dir = tmp_path / "datasets_cache"
    arrow_cache_dir.mkdir()
    calls = {}

    class FakeMetadata:
        fps = 20

        def __init__(self, repo_id, *, root=None):
            calls["metadata"] = (repo_id, root)

    def fake_create(repo_id, root, cache_root, delta_timestamps, dataset_meta):
        calls["arrow"] = (repo_id, root, cache_root, delta_timestamps, dataset_meta)
        return object()

    monkeypatch.setattr(_data_loader.lerobot_dataset, "LeRobotDatasetMetadata", FakeMetadata)
    monkeypatch.setattr(_data_loader, "_create_arrow_cached_lerobot_dataset", fake_create)

    data_config = _config.DataConfig(
        repo_id="owner/dataset",
        lerobot_dataset_root=str(dataset_root),
        lerobot_arrow_cache_dir=str(arrow_cache_dir),
        action_sequence_keys=("actions",),
    )
    model_config = pi0_config.Pi0Config(action_dim=7, action_horizon=3, max_token_len=48)
    dataset = _data_loader.create_torch_dataset(data_config, action_horizon=3, model_config=model_config)

    assert dataset is not None
    assert calls["metadata"] == ("owner/dataset", dataset_root.resolve())
    assert calls["arrow"][:4] == (
        "owner/dataset",
        dataset_root.resolve(),
        arrow_cache_dir.resolve(),
        {"actions": [0.0, 0.05, 0.1]},
    )


def test_with_real_dataset():
    config = _config.get_config("pi0_aloha_sim")
    config = dataclasses.replace(config, batch_size=4)

    loader = _data_loader.create_data_loader(
        config,
        # Skip since we may not have the data available.
        skip_norm_stats=True,
        num_batches=2,
        shuffle=True,
    )
    # Make sure that we can get the data config.
    assert loader.data_config().repo_id == config.data.repo_id

    batches = list(loader)

    assert len(batches) == 2

    for _, actions in batches:
        assert actions.shape == (config.batch_size, config.model.action_horizon, config.model.action_dim)


@pytest.mark.parametrize("joint", [False, True])
def test_franka_dataset_schema_and_label_mode_are_checked_before_reading(monkeypatch, tmp_path, joint):
    from openpi.shared import franka_mujoco_dataset as dataset_format

    info = dataset_format.export_metadata(joint_task_tolerance=False)

    class Metadata:
        fps = 10

        def __init__(self, *_args, **_kwargs):
            self.info = info

    monkeypatch.setattr(_data_loader.lerobot_dataset, "LeRobotDatasetMetadata", Metadata)
    monkeypatch.setattr(_data_loader.lerobot_dataset, "LeRobotDataset", lambda *_args, **_kwargs: object())
    cfg = _config.DataConfig(
        repo_id="owner/franka",
        lerobot_dataset_root=str(tmp_path),
        source_schema=dataset_format.SOURCE_SCHEMA,
        action_sequence_keys=("actions", "rotation_tolerance") if joint else ("actions",),
    )
    model = pi0_config.Pi0Config(action_dim=32)
    if joint:
        with pytest.raises(ValueError, match="labeled"):
            _data_loader.create_torch_dataset(cfg, 3, model)
    else:
        assert _data_loader.create_torch_dataset(cfg, 3, model) is not None
    info.clear()
    with pytest.raises(ValueError, match="source schema"):
        _data_loader.create_torch_dataset(cfg, 3, model)
