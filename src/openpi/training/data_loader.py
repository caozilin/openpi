from collections.abc import Iterator, Sequence
import hashlib
import json
import logging
import multiprocessing
import os
import pathlib
import re
import typing
from typing import Literal, Protocol, SupportsIndex, TypeVar

import datasets
import jax
import jax.numpy as jnp
import lerobot.common.datasets.lerobot_dataset as lerobot_dataset
import numpy as np
import torch

import openpi.models.model as _model
from openpi.shared import franka_mujoco_dataset as _franka_dataset
from openpi.shared import tasktol_real_dataset as _tasktol_real_dataset
import openpi.training.config as _config
from openpi.training.droid_rlds_dataset import DroidRldsDataset
import openpi.transforms as _transforms

T_co = TypeVar("T_co", covariant=True)
TrainingBatch = tuple[_model.Observation, _model.Actions] | tuple[
    _model.Observation, _model.Actions, _model.Observation | None
]


class Dataset(Protocol[T_co]):
    """Interface for a dataset with random access."""

    def __getitem__(self, index: SupportsIndex) -> T_co:
        raise NotImplementedError("Subclasses of Dataset should implement __getitem__.")

    def __len__(self) -> int:
        raise NotImplementedError("Subclasses of Dataset should implement __len__.")


class IterableDataset(Protocol[T_co]):
    """Interface for an iterable dataset."""

    def __iter__(self) -> Iterator[T_co]:
        raise NotImplementedError("Subclasses of IterableDataset should implement __iter__.")

    def __len__(self) -> int:
        raise NotImplementedError("Subclasses of Dataset should implement __len__.")


class DataLoader(Protocol[T_co]):
    """Interface for a data loader."""

    def data_config(self) -> _config.DataConfig:
        """Get the data config for this data loader."""
        raise NotImplementedError("Subclasses of DataLoader should implement data_config.")

    def __iter__(self) -> Iterator[T_co]:
        raise NotImplementedError("Subclasses of DataLoader should implement __iter__.")


def _flow_alignment_indices(root: pathlib.Path, dataset_length: int) -> tuple[np.ndarray, np.ndarray]:
    meta = root / "meta"
    index = json.loads((meta / "flow_alignment.json").read_text())
    journal = (meta / "conversion_state.jsonl").read_bytes()
    if (
        index["version"] != 1
        or index["status"] != "verified"
        or index["journal_sha256"] != hashlib.sha256(journal).hexdigest()
    ):
        raise ValueError("Flow-alignment index does not match the conversion journal; rerun the dataset audit.")
    episodes = [json.loads(line) for line in (meta / "episodes.jsonl").read_text().splitlines()]
    lengths = [episode["length"] for episode in episodes]
    starts = np.cumsum([0, *lengths], dtype=np.int64)
    if starts[-1] != dataset_length:
        raise ValueError("Flow-alignment episode lengths do not match the dataset.")
    seen = set()
    unpaired, paired = [], []
    for row in index["rows"]:
        variants = [row["nominal"]]
        if "tolerance" in row:
            variants.append(row["tolerance"])
        ranges = []
        for variant in variants:
            episode = variant["episode"]
            if (
                not 0 <= episode < len(lengths)
                or episode in seen
                or starts[episode] != variant["start"]
                or lengths[episode] != variant["frames"]
            ):
                raise ValueError("Invalid flow-alignment episode range.")
            seen.add(episode)
            ranges.append(np.arange(starts[episode], starts[episode + 1], dtype=np.int64))
        if len(ranges) == 2:
            paired.append(np.stack(ranges, axis=-1))
        else:
            unpaired.append(ranges[0])
    if len(seen) != len(lengths) or not unpaired or not paired:
        raise ValueError("Flow-alignment index must cover all episodes and include both strata.")
    return np.concatenate(unpaired), np.concatenate(paired)


def _tolerance_trajectory_indices(dataset) -> tuple[np.ndarray, np.ndarray]:
    while isinstance(dataset, TransformedDataset):
        dataset = dataset._dataset  # noqa: SLF001
    hf_dataset = getattr(dataset, "hf_dataset", None)
    if hf_dataset is None:
        raise ValueError("Tolerance-balanced sampling requires a LeRobot dataset with trajectory labels.")
    try:
        column = hf_dataset.with_format(None, columns=["trajectory_is_tolerance"])["trajectory_is_tolerance"]
    except (AttributeError, KeyError) as exc:
        raise ValueError("Tolerance-balanced sampling requires trajectory_is_tolerance in the dataset.") from exc
    if torch.is_tensor(column):
        column = column.detach().cpu().numpy()
    labels = np.asarray(column)
    if labels.ndim > 1:
        labels = labels.reshape(len(dataset), -1)
        if labels.shape[1] != 1:
            raise ValueError("trajectory_is_tolerance must contain one label per dataset row.")
        labels = labels[:, 0]
    if labels.shape != (len(dataset),) or not np.isin(labels, (0, 1)).all():
        raise ValueError("trajectory_is_tolerance must contain one binary label per dataset row.")
    nominal = np.flatnonzero(labels == 0)
    tolerance = np.flatnonzero(labels == 1)
    if not len(nominal) or not len(tolerance):
        raise ValueError("Tolerance-balanced sampling requires both nominal and tolerance rows.")
    return nominal, tolerance


class _ToleranceBalancedBatchSampler:
    def __init__(self, nominal, tolerance, batch_size, *, shuffle, seed, tolerance_sample_percent=50, start_step=0):
        if batch_size < 2 or batch_size % 2:
            raise ValueError("Tolerance-balanced sampling requires an even batch size of at least two.")
        if type(tolerance_sample_percent) is not int or not 0 < tolerance_sample_percent < 100:
            raise ValueError("tolerance_sample_percent must be an integer from 1 to 99.")
        if not len(nominal) or not len(tolerance):
            raise ValueError("Tolerance-balanced sampling requires both trajectory classes.")
        self.nominal = np.asarray(nominal, dtype=np.int64)
        self.tolerance = np.asarray(tolerance, dtype=np.int64)
        self.batch_size = batch_size
        self.tolerance_units = batch_size * tolerance_sample_percent
        # Round the cumulative number of tolerance rows, retaining carry across epochs.
        self.remainder = (50 + start_step * self.tolerance_units) % 100
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        self.num_batches = max(1, (len(self.nominal) + len(self.tolerance)) // batch_size)

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        for _ in range(self.num_batches):
            tolerance_count, self.remainder = divmod(self.remainder + self.tolerance_units, 100)
            indices = np.concatenate((
                self.rng.choice(self.nominal, self.batch_size - tolerance_count, replace=True),
                self.rng.choice(self.tolerance, tolerance_count, replace=True),
            ))
            if self.shuffle:
                self.rng.shuffle(indices)
            yield indices.tolist()


class _FlowAlignmentDataset:
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, indices):
        nominal, tolerance = indices
        return self.dataset[nominal], None if tolerance is None else self.dataset[tolerance]


class _FlowAlignmentBatchSampler:
    def __init__(self, unpaired, paired, batch_size, *, shuffle, seed, start_step=0):
        self.unpaired = unpaired
        self.paired = paired
        self.pair_count = batch_size // 6
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        self.step = start_step
        if batch_size < 6 or batch_size % 6 or not len(self):
            raise ValueError("Flow alignment needs complete groups of four unpaired and one paired nominal plus its replay.")

    def __len__(self):
        return min(len(self.unpaired) // (self.pair_count * 4), len(self.paired) // self.pair_count)

    def __iter__(self):
        nominal = self.rng.permutation(self.unpaired) if self.shuffle else self.unpaired
        pairs = self.rng.permutation(self.paired) if self.shuffle else self.paired
        for batch in range(len(self)):
            alignment_active = self.step >= _config.FLOW_ALIGNMENT_WARMUP_STEPS
            start = batch * self.pair_count
            indices = []
            for pair_index in range(start, start + self.pair_count):
                indices.extend((int(row), None) for row in nominal[pair_index * 4 : (pair_index + 1) * 4])
                paired_nominal, tolerance = pairs[pair_index]
                indices.append((int(paired_nominal), int(tolerance) if alignment_active else None))
            self.step += 1
            yield indices


def _collate_flow_alignment(items):
    nominal, tolerance = zip(*items, strict=True)
    replays = [{key: value for key, value in item.items() if key != "actions"}
               for item in tolerance if item is not None]
    return _collate_fn(nominal), _collate_fn(replays) if replays else None


def _find_arrow_cache_entry(cache_root: pathlib.Path, expected_num_rows: int) -> tuple[pathlib.Path, list[pathlib.Path]]:
    """Find one complete HF parquet cache entry without reading source Parquet files."""
    info_paths = [cache_root / "dataset_info.json"] if (cache_root / "dataset_info.json").is_file() else []
    if not info_paths:
        info_paths = sorted(cache_root.rglob("dataset_info.json"))

    matches: list[tuple[pathlib.Path, list[pathlib.Path]]] = []
    for info_path in info_paths:
        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))
            train_split = info.get("splits", {}).get("train", {})
            num_rows = train_split.get("num_examples")
            if num_rows is None and train_split.get("shard_lengths") is not None:
                num_rows = sum(train_split["shard_lengths"])
        except (OSError, TypeError, ValueError):
            continue

        arrow_files = sorted(
            (
                path
                for path in info_path.parent.glob("*.arrow")
                if re.fullmatch(r"parquet-train-\d+-of-\d+\.arrow", path.name)
            ),
            key=lambda path: int(path.name.split("-")[2]),
        )
        expected_shards = train_split.get("num_shards")
        if expected_shards is None and train_split.get("shard_lengths") is not None:
            expected_shards = len(train_split["shard_lengths"])
        has_all_shards = expected_shards is None or len(arrow_files) == expected_shards
        if num_rows == expected_num_rows and arrow_files and has_all_shards:
            matches.append((info_path.parent, arrow_files))

    if not matches:
        raise FileNotFoundError(
            f"No complete Arrow cache with {expected_num_rows} rows was found under {cache_root}. "
            "Keep the completed HF datasets cache, or pass its exact cache-entry directory."
        )
    if len(matches) > 1:
        locations = "\n".join(f"  - {entry}" for entry, _ in matches)
        raise RuntimeError(
            "Multiple matching Arrow cache entries were found. Pass one exact directory containing "
            f"dataset_info.json:\n{locations}"
        )
    return matches[0]


class ArrowCachedLeRobotDataset(lerobot_dataset.LeRobotDataset):
    """Read-only LeRobot dataset backed directly by a completed HF Arrow cache."""

    def __init__(
        self,
        repo_id: str,
        dataset_root: pathlib.Path,
        arrow_cache_root: pathlib.Path,
        delta_timestamps: dict[str, list[float]],
        dataset_meta,
    ):
        torch.utils.data.Dataset.__init__(self)
        if dataset_meta.video_keys:
            raise ValueError("Arrow-only loading supports embedded images, but not LeRobot video features.")

        cache_entry, arrow_files = _find_arrow_cache_entry(arrow_cache_root, dataset_meta.total_frames)
        logging.info("Loading %d memory-mapped Arrow shards directly from %s", len(arrow_files), cache_entry)
        shards = [datasets.Dataset.from_file(str(path)) for path in arrow_files]
        hf_dataset = datasets.concatenate_datasets(shards) if len(shards) > 1 else shards[0]
        if len(hf_dataset) != dataset_meta.total_frames:
            raise RuntimeError(
                f"Arrow cache row count mismatch: expected {dataset_meta.total_frames}, found {len(hf_dataset)}"
            )
        expected_features = lerobot_dataset.get_hf_features_from_features(dataset_meta.features)
        if hf_dataset.features != expected_features:
            raise ValueError("Arrow cache features do not match dataset metadata; regenerate the Arrow cache")
        hf_dataset.set_transform(lerobot_dataset.hf_transform_to_torch)

        self.repo_id = repo_id
        self.root = dataset_root
        self.image_transforms = None
        self.delta_timestamps = delta_timestamps
        self.episodes = None
        self.tolerance_s = 1e-4
        self.revision = lerobot_dataset.CODEBASE_VERSION
        self.video_backend = None
        self.delta_indices = None
        self.image_writer = None
        self.episode_buffer = None
        self.meta = dataset_meta
        self.stats = dataset_meta.stats
        self.hf_dataset = hf_dataset
        self.episode_data_index = lerobot_dataset.get_episode_data_index(dataset_meta.episodes, None)

        # The cache was produced by the normal LeRobot constructor, which already validated all timestamps. Avoid
        # scanning the full memory-mapped dataset again here so cache-only startup remains lightweight.
        lerobot_dataset.check_delta_timestamps(delta_timestamps, self.fps, self.tolerance_s)
        self.delta_indices = lerobot_dataset.get_delta_indices(delta_timestamps, self.fps)


def _create_arrow_cached_lerobot_dataset(
    repo_id: str,
    dataset_root: pathlib.Path,
    arrow_cache_root: pathlib.Path,
    delta_timestamps: dict[str, list[float]],
    dataset_meta,
):
    """Construct LeRobot's read path from memory-mapped Arrow shards and local metadata only."""
    return ArrowCachedLeRobotDataset(repo_id, dataset_root, arrow_cache_root, delta_timestamps, dataset_meta)


class TransformedDataset(Dataset[T_co]):
    def __init__(self, dataset: Dataset, transforms: Sequence[_transforms.DataTransformFn]):
        self._dataset = dataset
        self._transform = _transforms.compose(transforms)

    def __getitem__(self, index: SupportsIndex) -> T_co:
        return self._transform(self._dataset[index])

    def __len__(self) -> int:
        return len(self._dataset)


class IterableTransformedDataset(IterableDataset[T_co]):
    def __init__(
        self,
        dataset: IterableDataset,
        transforms: Sequence[_transforms.DataTransformFn],
        *,
        is_batched: bool = False,
    ):
        self._dataset = dataset
        self._transform = _transforms.compose(transforms)
        self._is_batched = is_batched

    def __iter__(self):
        for sample in self._dataset:
            if self._is_batched:
                # Transforms are designed to be applied to individual samples. So we need to split the batch into
                # individual samples and apply the transform to each sample individually.
                batch_size = next(v.shape[0] for v in sample.values())

                # Split batch into individual samples using tree_map
                individual_samples = [jax.tree.map(lambda x: x[i], sample) for i in range(batch_size)]  # noqa: B023

                # Transform each sample
                transformed = [self._transform(s) for s in individual_samples]

                # Recombine batch with tree_map
                yield jax.tree.map(lambda *x: np.stack(x, axis=0), *transformed)
            else:
                yield self._transform(sample)

    def __len__(self) -> int:
        return len(self._dataset)


class FakeDataset(Dataset):
    def __init__(self, model_config: _model.BaseModelConfig, num_samples: int):
        self._num_samples = num_samples
        self._observation_spec, self._action_spec = model_config.inputs_spec()

    def __getitem__(self, index: SupportsIndex) -> dict:
        rng = jax.random.key(index.__index__())

        def make_from_spec(spec: jax.ShapeDtypeStruct):
            nonlocal rng
            rng, data_rng = jax.random.split(rng)
            # Remove the batch dimension.
            shape = spec.shape[1:]
            if spec.dtype == jnp.float32:
                return jax.random.uniform(data_rng, shape=shape, minval=-1.0, maxval=1.0)
            if spec.dtype == jnp.int32:
                return jax.random.randint(data_rng, shape=shape, minval=0, maxval=2048)
            return jnp.zeros(shape=shape, dtype=spec.dtype)

        observation = jax.tree.map(make_from_spec, self._observation_spec)
        action = jax.tree.map(make_from_spec, self._action_spec)

        return {
            **observation.to_dict(),
            "actions": action,
        }

    def __len__(self) -> int:
        return self._num_samples


def create_torch_dataset(
    data_config: _config.DataConfig, action_horizon: int, model_config: _model.BaseModelConfig
) -> Dataset:
    """Create a dataset for training."""
    repo_id = data_config.repo_id
    if repo_id is None:
        raise ValueError("Repo ID is not set. Cannot create dataset.")
    if repo_id == "fake":
        return FakeDataset(model_config, num_samples=1024)

    dataset_root = None
    if data_config.lerobot_dataset_root is not None:
        dataset_root = pathlib.Path(data_config.lerobot_dataset_root).expanduser().resolve()
        if not dataset_root.is_dir():
            raise FileNotFoundError(f"LeRobot dataset directory does not exist: {dataset_root}")

    if data_config.hf_datasets_cache_dir is not None:
        cache_dir = pathlib.Path(data_config.hf_datasets_cache_dir).expanduser().resolve()
        if not cache_dir.is_dir():
            raise FileNotFoundError(f"Hugging Face datasets cache directory does not exist: {cache_dir}")
        # `datasets.load_dataset(cache_dir=None)` reads this module-level setting.
        # Updating both values also keeps child data-loader processes consistent.
        datasets.config.HF_DATASETS_CACHE = str(cache_dir)
        os.environ["HF_DATASETS_CACHE"] = str(cache_dir)
    else:
        cache_dir = pathlib.Path(datasets.config.HF_DATASETS_CACHE)

    logging.info(
        "Loading LeRobot dataset %s from %s (Hugging Face datasets cache: %s)",
        repo_id,
        dataset_root or "the configured LeRobot home",
        cache_dir,
    )
    dataset_meta = lerobot_dataset.LeRobotDatasetMetadata(repo_id, root=dataset_root)
    if data_config.source_schema is not None:
        if dataset_meta.info.get("source_schema") != data_config.source_schema:
            raise ValueError(f"Dataset requires source schema {data_config.source_schema}; reconvert the raw data")
        if data_config.source_schema == _franka_dataset.SOURCE_SCHEMA:
            _franka_dataset.validate_export_info(
                dataset_meta.info, joint_task_tolerance="rotation_tolerance" in data_config.action_sequence_keys,
            )
        elif data_config.source_schema == _tasktol_real_dataset.SOURCE_SCHEMA:
            _tasktol_real_dataset.validate_export_info(dataset_meta.info)
    beast_config = getattr(model_config, "beast", None)
    start = -1 if beast_config and beast_config.anchor else 0
    delta_timestamps = {
        key: [t / dataset_meta.fps for t in range(start, action_horizon)] for key in data_config.action_sequence_keys
    }
    if data_config.lerobot_arrow_cache_dir is not None:
        if dataset_root is None:
            raise ValueError("lerobot_dataset_root is required when loading directly from an Arrow cache")
        arrow_cache_root = pathlib.Path(data_config.lerobot_arrow_cache_dir).expanduser().resolve()
        if not arrow_cache_root.is_dir():
            raise FileNotFoundError(f"LeRobot Arrow cache directory does not exist: {arrow_cache_root}")
        dataset = _create_arrow_cached_lerobot_dataset(
            repo_id, dataset_root, arrow_cache_root, delta_timestamps, dataset_meta
        )
    else:
        dataset = lerobot_dataset.LeRobotDataset(
            data_config.repo_id,
            root=dataset_root,
            delta_timestamps=delta_timestamps,
        )

    if data_config.prompt_from_task:
        dataset = TransformedDataset(dataset, [_transforms.PromptFromLeRobotTask(dataset_meta.tasks)])

    return dataset


def create_rlds_dataset(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    *,
    shuffle: bool = False,
) -> Dataset:
    # At the moment, we only support DROID for RLDS datasets.
    return DroidRldsDataset(
        data_dir=data_config.rlds_data_dir,
        batch_size=batch_size,
        shuffle=shuffle,
        action_chunk_size=action_horizon,
        action_space=data_config.action_space,
        datasets=data_config.datasets,
    )


def transform_dataset(dataset: Dataset, data_config: _config.DataConfig, *, skip_norm_stats: bool = False) -> Dataset:
    """Transform the dataset by applying the data transforms."""
    norm_stats = {}
    if data_config.repo_id != "fake" and not skip_norm_stats:
        if data_config.norm_stats is None:
            raise ValueError(
                "Normalization stats not found. "
                "Make sure to run `scripts/compute_norm_stats.py --config-name=<your-config>`."
            )
        norm_stats = data_config.norm_stats

    return TransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
    )


def transform_iterable_dataset(
    dataset: IterableDataset,
    data_config: _config.DataConfig,
    *,
    skip_norm_stats: bool = False,
    is_batched: bool = False,
) -> IterableDataset:
    """Transform the dataset by applying the data transforms."""
    norm_stats = {}
    if data_config.repo_id != "fake" and not skip_norm_stats:
        if data_config.norm_stats is None:
            raise ValueError(
                "Normalization stats not found. "
                "Make sure to run `scripts/compute_norm_stats.py --config-name=<your-config>`."
            )
        norm_stats = data_config.norm_stats

    return IterableTransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
        is_batched=is_batched,
    )


def create_data_loader(
    config: _config.TrainConfig,
    *,
    sharding: jax.sharding.Sharding | None = None,
    shuffle: bool = False,
    num_batches: int | None = None,
    skip_norm_stats: bool = False,
    framework: Literal["jax", "pytorch"] = "jax",
    start_step: int = 0,
) -> DataLoader[TrainingBatch]:
    """Create a data loader for training.

    Args:
        config: The training configuration.
        sharding: The sharding to use for the data loader (JAX only).
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return.
        skip_norm_stats: Whether to skip data normalization.
        framework: The framework to use ("jax" or "pytorch").
        start_step: Number of completed steps, used to skip replay decoding during flow-alignment warmup.
    """
    data_config = config.data.create(config.assets_dirs, config.model)
    logging.info(f"data_config: {data_config}")

    if config.tolerance_flow_alignment:
        if framework != "jax" or config.fsdp_devices != 1 or data_config.lerobot_dataset_root is None:
            raise ValueError("Flow alignment requires local LeRobot data and JAX data parallelism (FSDP=1).")
        devices = jax.device_count()
        if config.batch_size < 6 * devices or config.batch_size % (6 * devices):
            raise ValueError("Flow alignment requires whole groups of five nominal samples and one replay per device.")
        root = pathlib.Path(data_config.lerobot_dataset_root).expanduser()
        dataset = create_torch_dataset(data_config, config.model.action_horizon, config.model)
        unpaired, paired = _flow_alignment_indices(root, len(dataset))
        dataset = transform_dataset(dataset, data_config, skip_norm_stats=skip_norm_stats)
        loader = TorchDataLoader(
            _FlowAlignmentDataset(dataset),
            local_batch_size=config.batch_size * 5 // 6,
            sharding=sharding,
            num_batches=num_batches,
            num_workers=config.num_workers,
            seed=config.seed,
            batch_sampler=_FlowAlignmentBatchSampler(
                unpaired, paired, config.batch_size, shuffle=shuffle, seed=config.seed, start_step=start_step,
            ),
            collate_fn=_collate_flow_alignment,
        )
        return DataLoaderImpl(data_config, loader, flow_alignment=True)

    if data_config.rlds_data_dir is not None:
        if config.tolerance_balanced_sampling:
            raise ValueError("Tolerance-balanced sampling is supported only for labeled LeRobot datasets.")
        return create_rlds_data_loader(
            data_config,
            action_horizon=config.model.action_horizon,
            batch_size=config.batch_size,
            sharding=sharding,
            shuffle=shuffle,
            num_batches=num_batches,
            skip_norm_stats=skip_norm_stats,
            framework=framework,
        )
    return create_torch_data_loader(
        data_config,
        model_config=config.model,
        action_horizon=config.model.action_horizon,
        batch_size=config.batch_size,
        sharding=sharding,
        shuffle=shuffle,
        num_batches=num_batches,
        num_workers=config.num_workers,
        seed=config.seed,
        skip_norm_stats=skip_norm_stats,
        framework=framework,
        tolerance_balanced_sampling=config.tolerance_balanced_sampling,
        tolerance_sample_percent=config.tolerance_sample_percent,
        start_step=start_step,
    )


def create_torch_data_loader(
    data_config: _config.DataConfig,
    model_config: _model.BaseModelConfig,
    action_horizon: int,
    batch_size: int,
    *,
    sharding: jax.sharding.Sharding | None = None,
    skip_norm_stats: bool = False,
    shuffle: bool = False,
    num_batches: int | None = None,
    repeat: bool = True,
    num_workers: int = 0,
    seed: int = 0,
    framework: str = "jax",
    tolerance_balanced_sampling: bool = False,
    tolerance_sample_percent: int = 50,
    start_step: int = 0,
) -> DataLoader[tuple[_model.Observation, _model.Actions]]:
    """Create a data loader for training.

    Args:
        data_config: The data configuration.
        action_horizon: The action horizon.
        batch_size: The batch size.
        sharding: The sharding to use for the data loader. If None, the data loader will
            use a single device sharding.
        skip_norm_stats: Whether to skip data normalization.
        shuffle: Whether to shuffle the data.
        repeat: Whether to cycle over the dataset after one pass.
        num_batches: Maximum number of batches to return. If repeat is true, the loader
            cycles over the dataset as needed. If not provided, it iterates indefinitely
            when repeat is true or once when repeat is false.
        num_workers: The number of worker processes to use. If zero, the data loader will
            execute in the main process.
        seed: The seed to use for shuffling the data.
    """
    if tolerance_balanced_sampling and framework != "jax":
        raise ValueError("Tolerance-balanced sampling currently requires the JAX training loader.")
    dataset = create_torch_dataset(data_config, action_horizon, model_config)
    tolerance_indices = _tolerance_trajectory_indices(dataset) if tolerance_balanced_sampling else None
    dataset = transform_dataset(dataset, data_config, skip_norm_stats=skip_norm_stats)

    # Use TorchDataLoader for both frameworks
    # For PyTorch DDP, create DistributedSampler and divide batch size by world size
    # For JAX, divide by process count
    sampler = None
    if framework == "pytorch":
        if torch.distributed.is_initialized():
            sampler = torch.utils.data.distributed.DistributedSampler(
                dataset,
                num_replicas=torch.distributed.get_world_size(),
                rank=torch.distributed.get_rank(),
                shuffle=shuffle,
                drop_last=True,
            )
            local_batch_size = batch_size // torch.distributed.get_world_size()
        else:
            local_batch_size = batch_size
    else:
        local_batch_size = batch_size // jax.process_count()

    batch_sampler = None
    if tolerance_indices is not None:
        if batch_size % jax.process_count():
            raise ValueError("Tolerance-balanced sampling requires batch size divisible by JAX process count.")
        nominal, tolerance = tolerance_indices
        batch_sampler = _ToleranceBalancedBatchSampler(
            nominal,
            tolerance,
            local_batch_size,
            shuffle=shuffle,
            seed=seed,
            tolerance_sample_percent=tolerance_sample_percent,
            start_step=start_step,
        )

    logging.info(f"local_batch_size: {local_batch_size}")
    data_loader = TorchDataLoader(
        dataset,
        local_batch_size=local_batch_size,
        sharding=None if framework == "pytorch" else sharding,
        shuffle=(sampler is None and shuffle),  # Don't shuffle if using sampler
        sampler=sampler,
        num_batches=num_batches,
        repeat=repeat,
        num_workers=num_workers,
        seed=seed,
        framework=framework,
        batch_sampler=batch_sampler,
    )

    return DataLoaderImpl(data_config, data_loader)


def create_rlds_data_loader(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    *,
    sharding: jax.sharding.Sharding | None = None,
    skip_norm_stats: bool = False,
    shuffle: bool = False,
    num_batches: int | None = None,
    framework: str = "jax",
) -> DataLoader[tuple[_model.Observation, _model.Actions]]:
    """Create an RLDS data loader for training.

    Note: This data loader requires some extra dependencies -- see examples/droid/README_train.md

    Args:
        data_config: The data configuration.
        action_horizon: The action horizon.
        batch_size: The batch size.
        sharding: The sharding to use for the data loader. If None, the data loader will
            use a single device sharding.
        skip_norm_stats: Whether to skip data normalization.
        shuffle: Whether to shuffle the data.
        num_batches: Determines the number of batches to return. If the number exceeds the
            number of batches in the dataset, the data loader will loop over the dataset.
            If not provided, will iterate over the dataset indefinitely.
    """
    if framework == "pytorch":
        raise NotImplementedError("PyTorch RLDS data loader is not supported yet")
    dataset = create_rlds_dataset(data_config, action_horizon, batch_size, shuffle=shuffle)
    dataset = transform_iterable_dataset(dataset, data_config, skip_norm_stats=skip_norm_stats, is_batched=True)

    data_loader = RLDSDataLoader(
        dataset,
        sharding=sharding,
        num_batches=num_batches,
    )

    return DataLoaderImpl(data_config, data_loader)


class TorchDataLoader:
    """Torch data loader implementation."""

    def __init__(
        self,
        dataset,
        local_batch_size: int,
        *,
        sharding: jax.sharding.Sharding | None = None,
        shuffle: bool = False,
        sampler: torch.utils.data.Sampler | None = None,
        num_batches: int | None = None,
        repeat: bool = True,
        num_workers: int = 0,
        seed: int = 0,
        framework: str = "jax",
        batch_sampler=None,
        collate_fn=None,
    ):
        """Create a PyTorch data loader.

        Args:
            dataset: The dataset to load.
            local_batch_size: The local batch size for each process.
            sharding: The sharding to use for the data loader.
            shuffle: Whether to shuffle the data.
            num_batches: Maximum number of batches to return.
            repeat: Whether to cycle over the dataset after one pass.
            num_workers: The number of worker processes to use. If zero, the data loader will
                execute in the main process.
            seed: The seed to use for shuffling the data.
        """
        if jax.process_count() > 1:
            raise NotImplementedError("Data loading with multiple processes is not supported.")

        if len(dataset) < local_batch_size:
            raise ValueError(f"Local batch size ({local_batch_size}) is larger than the dataset size ({len(dataset)}).")

        # Store sharding - None for PyTorch, JAX sharding for JAX
        self._sharding = sharding
        if sharding is None and framework == "jax":
            # Use data parallel sharding by default for JAX only.
            self._sharding = jax.sharding.NamedSharding(
                jax.sharding.Mesh(jax.devices(), ("B",)),
                jax.sharding.PartitionSpec("B"),
            )
        self._num_batches = num_batches
        self._repeat = repeat

        mp_context = None
        if num_workers > 0:
            mp_context = multiprocessing.get_context("spawn")

        generator = torch.Generator()
        generator.manual_seed(seed)
        batch_options = {"batch_sampler": batch_sampler} if batch_sampler is not None else {
            "batch_size": local_batch_size,
            "shuffle": sampler is None and shuffle,
            "sampler": sampler,
            "drop_last": True,
        }
        self._data_loader = torch.utils.data.DataLoader(
            typing.cast(torch.utils.data.Dataset, dataset),
            num_workers=num_workers,
            multiprocessing_context=mp_context,
            persistent_workers=num_workers > 0,
            collate_fn=collate_fn if collate_fn is not None else _collate_fn,
            worker_init_fn=_worker_init_fn,
            generator=generator,
            **batch_options,
        )

    @property
    def torch_loader(self) -> torch.utils.data.DataLoader:
        return self._data_loader

    def __iter__(self):
        num_items = 0
        while True:
            data_iter = iter(self._data_loader)
            while True:
                if self._num_batches is not None and num_items >= self._num_batches:
                    return
                try:
                    batch = next(data_iter)
                except StopIteration:
                    break  # We've exhausted the dataset.
                num_items += 1
                # For JAX, convert to sharded arrays; for PyTorch, return torch tensors
                if self._sharding is not None:
                    yield jax.tree.map(lambda x: jax.make_array_from_process_local_data(self._sharding, x), batch)
                else:
                    yield jax.tree.map(torch.as_tensor, batch)
            if not self._repeat:
                return


def _collate_fn(items):
    """Collate the batch elements into batched numpy arrays."""
    # Make sure to convert to numpy arrays before stacking since some of the incoming elements
    # may be JAX arrays.
    return jax.tree.map(lambda *xs: np.stack([np.asarray(x) for x in xs], axis=0), *items)


def _worker_init_fn(worker_id: int) -> None:
    """Tell JAX inside the worker process not to preallocate the GPU memory."""
    # NOTE: This is called after jax is imported inside the worker process. This
    # means that this approach will not work for selecting the backend.
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"


class RLDSDataLoader:
    """Shallow wrapper around the DROID data loader to make it compatible with openpi.

    All batching already happens in the DROID dataset, so we don't need to do anything here.
    """

    def __init__(
        self,
        dataset: DroidRldsDataset,
        *,
        sharding: jax.sharding.Sharding | None = None,
        num_batches: int | None = None,
    ):
        self._dataset = dataset
        self._num_batches = num_batches

        if jax.process_count() > 1:
            raise NotImplementedError("Data loading with multiple processes is not supported.")

        if sharding is None:
            # Use data parallel sharding by default.
            sharding = jax.sharding.NamedSharding(
                jax.sharding.Mesh(jax.devices(), ("B",)),
                jax.sharding.PartitionSpec("B"),
            )

        self._sharding = sharding
        self._num_batches = num_batches

    def __iter__(self):
        num_items = 0
        while True:
            data_iter = iter(self._dataset)
            while True:
                if self._num_batches is not None and num_items >= self._num_batches:
                    return
                try:
                    batch = next(data_iter)
                except StopIteration:
                    break  # We've exhausted the dataset. Create a new iterator and start over.
                num_items += 1
                yield jax.tree.map(lambda x: jax.make_array_from_process_local_data(self._sharding, x), batch)


class DataLoaderImpl(DataLoader):
    def __init__(
        self, data_config: _config.DataConfig, data_loader: TorchDataLoader | RLDSDataLoader, *, flow_alignment=False,
    ):
        self._data_config = data_config
        self._data_loader = data_loader
        self._flow_alignment = flow_alignment

    def data_config(self) -> _config.DataConfig:
        return self._data_config

    def __iter__(self):
        for batch in self._data_loader:
            if self._flow_alignment:
                nominal, tolerance = batch
                yield (
                    _model.Observation.from_dict(nominal),
                    nominal["actions"],
                    _model.Observation.from_dict(tolerance) if tolerance is not None else None,
                )
            else:
                yield _model.Observation.from_dict(batch), batch["actions"]
