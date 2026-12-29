"""See _CONFIGS for the list of available configs."""

import abc
from collections.abc import Sequence
import dataclasses
import difflib
import logging
import math
import pathlib
import re
from typing import Any, Literal, Protocol, TypeAlias

import etils.epath as epath
import flax.nnx as nnx
from typing_extensions import override
import tyro

import openpi.models.model as _model
from openpi.models import beast
import openpi.models.pi0_config as pi0_config
import openpi.models.pi0_fast as pi0_fast
import openpi.models.tokenizer as _tokenizer
import openpi.policies.aloha_policy as aloha_policy
import openpi.policies.droid_policy as droid_policy
import openpi.policies.franka_mujoco_policy as franka_mujoco_policy
import openpi.policies.libero_joint_policy as libero_joint_policy
import openpi.policies.libero_policy as libero_policy
from openpi.shared import franka_mujoco_dataset as _franka_dataset
from openpi.shared import libero_joint_dataset as _libero_joint_dataset
from openpi.shared import tasktol_real_dataset as _tasktol_real_dataset
import openpi.shared.download as _download
import openpi.shared.normalize as _normalize
import openpi.training.droid_rlds_dataset as droid_rlds_dataset
import openpi.training.misc.polaris_config as polaris_config
import openpi.training.misc.roboarena_config as roboarena_config
import openpi.training.optimizer as _optimizer
import openpi.training.weight_loaders as weight_loaders
import openpi.transforms as _transforms

ModelType: TypeAlias = _model.ModelType
# Work around a tyro issue with using nnx.filterlib.Filter directly.
Filter: TypeAlias = nnx.filterlib.Filter


@dataclasses.dataclass(frozen=True)
class AssetsConfig:
    """Determines the location of assets (e.g., norm stats) that will be used to set up the data pipeline.

    These assets will be replicated inside the checkpoint under the `assets/asset_id` directory.

    This can be used to load assets from a different checkpoint (e.g., base model checkpoint) or some other
    centralized location. For example, to load the norm stats for the Trossen robot from the base model checkpoint
    during fine-tuning, use:

    ```
    AssetsConfig(
        assets_dir="gs://openpi-assets/checkpoints/pi0_base/assets",
        asset_id="trossen",
    )
    ```
    """

    # Assets directory. If not provided, the config assets_dirs will be used. This is useful to load assets from
    # a different checkpoint (e.g., base model checkpoint) or some other centralized location.
    assets_dir: str | None = None

    # Asset id. If not provided, the repo id will be used. This allows users to reference assets that describe
    # different robot platforms.
    asset_id: str | None = None


@dataclasses.dataclass(frozen=True)
class DataConfig:
    # LeRobot repo id. If None, fake data will be created.
    repo_id: str | None = None
    # Full path to an existing local LeRobot dataset. If provided, the loader reads
    # this directory directly instead of resolving the dataset under HF_LEROBOT_HOME.
    lerobot_dataset_root: str | None = None
    # Existing Hugging Face datasets cache to reuse for the Parquet-to-Arrow view.
    # Keeping this explicit prevents training from creating another cache on the root disk.
    hf_datasets_cache_dir: str | None = None
    # Optional Hugging Face datasets cache (or a specific completed cache entry) to load directly from Arrow.
    # This permits training with only the LeRobot metadata and the generated Arrow files.
    lerobot_arrow_cache_dir: str | None = None
    # Required source schema recorded by the dataset converter in LeRobot info.json.
    source_schema: str | None = None
    # Directory within the assets directory containing the data assets.
    asset_id: str | None = None
    # Contains precomputed normalization stats. If None, normalization will not be performed.
    norm_stats: dict[str, _transforms.NormStats] | None = None

    # Used to adopt the inputs from a dataset specific format to a common format
    # which is expected by the data transforms.
    repack_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # Data transforms, typically include robot specific transformations. Will be applied
    # before the data is normalized. See `model.Observation` and `model.Actions` to learn about the
    # normalized data.
    data_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # Model specific transforms. Will be applied after the data is normalized.
    model_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # If true, will use quantile normalization. Otherwise, normal z-score normalization will be used.
    use_quantile_norm: bool = False

    # Names of keys that will be used by the data loader to generate the action sequence. The length of the
    # sequence is defined by the `action_horizon` field in the model config. This should be adjusted if your
    # LeRobot dataset is using different keys to represent the action.
    action_sequence_keys: Sequence[str] = ("actions",)

    # If true, will use the LeRobot dataset task to define the prompt.
    prompt_from_task: bool = False

    # Only used for RLDS data loader (ie currently only used for DROID).
    rlds_data_dir: str | None = None
    # Action space for DROID dataset.
    action_space: droid_rlds_dataset.DroidActionSpace | None = None
    # List of datasets to sample from: name, version, weight, and optionally filter_dict_path
    datasets: Sequence[droid_rlds_dataset.RLDSDataset] = ()


class GroupFactory(Protocol):
    def __call__(self, model_config: _model.BaseModelConfig) -> _transforms.Group:
        """Create a group."""


@dataclasses.dataclass(frozen=True)
class ModelTransformFactory(GroupFactory):
    """Creates model transforms for standard pi0 models."""

    # If provided, will determine the default prompt that be used by the model.
    default_prompt: str | None = None

    def __call__(self, model_config: _model.BaseModelConfig) -> _transforms.Group:
        match model_config.model_type:
            case _model.ModelType.PI0:
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizePrompt(
                            _tokenizer.PaligemmaTokenizer(model_config.max_token_len),
                        ),
                        _transforms.PadStatesAndActions(model_config.action_dim),
                    ],
                )
            case _model.ModelType.PI05:
                assert isinstance(model_config, pi0_config.Pi0Config)
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizePrompt(
                            _tokenizer.PaligemmaTokenizer(model_config.max_token_len),
                            discrete_state_input=model_config.discrete_state_input,
                        ),
                        _transforms.PadStatesAndActions(model_config.action_dim),
                    ],
                )
            case _model.ModelType.PI0_FAST:
                tokenizer_cls = (
                    _tokenizer.FASTTokenizer
                    if model_config.fast_model_tokenizer is None
                    else model_config.fast_model_tokenizer
                )
                tokenizer_kwargs = (
                    {} if model_config.fast_model_tokenizer_kwargs is None else model_config.fast_model_tokenizer_kwargs
                )
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizeFASTInputs(
                            tokenizer_cls(model_config.max_token_len, **tokenizer_kwargs),
                        ),
                    ],
                    outputs=[
                        _transforms.ExtractFASTActions(
                            tokenizer_cls(model_config.max_token_len, **tokenizer_kwargs),
                            action_horizon=model_config.action_horizon,
                            action_dim=model_config.action_dim,
                        )
                    ],
                )


@dataclasses.dataclass(frozen=True)
class DataConfigFactory(abc.ABC):
    # The LeRobot repo id.
    repo_id: str = tyro.MISSING
    # Optional full path to an existing local LeRobot dataset.
    lerobot_dataset_root: str | None = None
    # Optional Hugging Face datasets cache directory shared by normalization and training.
    hf_datasets_cache_dir: str | None = None
    # Optional cache-only input. May point at HF_DATASETS_CACHE or directly at a completed cache entry.
    lerobot_arrow_cache_dir: str | None = None
    # Determines how the assets will be loaded.
    assets: AssetsConfig = dataclasses.field(default_factory=AssetsConfig)
    # Base config that will be updated by the factory.
    base_config: tyro.conf.Suppress[DataConfig | None] = None

    @abc.abstractmethod
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        """Create a data config."""

    def create_base_config(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repo_id = self.repo_id if self.repo_id is not tyro.MISSING else None
        asset_id = self.assets.asset_id or repo_id
        return dataclasses.replace(
            self.base_config or DataConfig(),
            repo_id=repo_id,
            lerobot_dataset_root=self.lerobot_dataset_root,
            hf_datasets_cache_dir=self.hf_datasets_cache_dir,
            lerobot_arrow_cache_dir=self.lerobot_arrow_cache_dir,
            asset_id=asset_id,
            norm_stats=self._load_norm_stats(epath.Path(self.assets.assets_dir or assets_dirs), asset_id),
            use_quantile_norm=model_config.model_type != ModelType.PI0,
        )

    def _load_norm_stats(self, assets_dir: epath.Path, asset_id: str | None) -> dict[str, _transforms.NormStats] | None:
        if asset_id is None:
            return None
        try:
            data_assets_dir = str(assets_dir / asset_id)
            norm_stats = _normalize.load(_download.maybe_download(data_assets_dir))
            logging.info(f"Loaded norm stats from {data_assets_dir}")
            return norm_stats
        except FileNotFoundError:
            logging.info(f"Norm stats not found in {data_assets_dir}, skipping.")
        return None


@dataclasses.dataclass(frozen=True)
class FakeDataConfig(DataConfigFactory):
    repo_id: str = "fake"

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        return DataConfig(repo_id=self.repo_id)


@dataclasses.dataclass(frozen=True)
class SimpleDataConfig(DataConfigFactory):
    # Factory for the data transforms.
    data_transforms: tyro.conf.Suppress[GroupFactory] = dataclasses.field(default_factory=GroupFactory)
    # Factory for the model transforms.
    model_transforms: tyro.conf.Suppress[GroupFactory] = dataclasses.field(default_factory=ModelTransformFactory)

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            data_transforms=self.data_transforms(model_config),
            model_transforms=self.model_transforms(model_config),
        )


@dataclasses.dataclass(frozen=True)
class LeRobotAlohaDataConfig(DataConfigFactory):
    # If true, will convert joint dimensions to deltas with respect to the current state before passing to the model.
    # Gripper dimensions will remain in absolute values.
    use_delta_joint_actions: bool = True
    # If provided, will be injected into the input data if the "prompt" key is not present.
    default_prompt: str | None = None
    # If true, this will convert the joint and gripper values from the standard Aloha space to
    # the space used by the pi internal runtime which was used to train the base model. People who
    # use standard Aloha data should set this to true.
    adapt_to_pi: bool = True

    # Repack transforms.
    repack_transforms: tyro.conf.Suppress[_transforms.Group] = dataclasses.field(
        default=_transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "images": {"cam_high": "observation.images.top"},
                        "state": "observation.state",
                        "actions": "action",
                    }
                )
            ]
        )
    )
    # Action keys that will be used to read the action sequence from the dataset.
    action_sequence_keys: Sequence[str] = ("action",)

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        data_transforms = _transforms.Group(
            inputs=[aloha_policy.AlohaInputs(adapt_to_pi=self.adapt_to_pi)],
            outputs=[aloha_policy.AlohaOutputs(adapt_to_pi=self.adapt_to_pi)],
        )
        if self.use_delta_joint_actions:
            delta_action_mask = _transforms.make_bool_mask(6, -1, 6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        model_transforms = ModelTransformFactory(default_prompt=self.default_prompt)(model_config)

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=self.repack_transforms,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=self.action_sequence_keys,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotLiberoDataConfig(DataConfigFactory):
    """
    This config is used to configure transforms that are applied at various parts of the data pipeline.
    For your own dataset, you can copy this class and modify the transforms to match your dataset based on the
    comments below.
    """

    extra_delta_transform: bool = False
    main_view_only: bool = False

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        # The repack transform is *only* applied to the data coming from the dataset,
        # and *not* during inference. We can use it to make inputs from the dataset look
        # as close as possible to those coming from the inference environment (e.g. match the keys).
        # Below, we match the keys in the dataset (which we defined in the data conversion script) to
        # the keys we use in our inference pipeline (defined in the inference script for libero).
        # For your own dataset, first figure out what keys your environment passes to the policy server
        # and then modify the mappings below so your dataset's keys get matched to those target keys.
        # The repack transform simply remaps key names here.
        beast_config = getattr(model_config, "beast", None)
        anchored = bool(beast_config and beast_config.anchor)
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        **({"actions_is_pad": "actions_is_pad"} if anchored else {}),
                        "observation/image": "image",
                        **({} if self.main_view_only else {"observation/wrist_image": "wrist_image"}),
                        "observation/state": "state",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )

        # The data transforms are applied to the data coming from the dataset *and* during inference.
        # Below, we define the transforms for data going into the model (``inputs``) and the transforms
        # for data coming out of the model (``outputs``) (the latter is only used during inference).
        # We defined these transforms in `libero_policy.py`. You can check the detailed comments there for
        # how to modify the transforms to match your dataset. Once you created your own transforms, you can
        # replace the transforms below with your own.
        data_transforms = _transforms.Group(
            inputs=[libero_policy.LiberoInputs(
                model_type=model_config.model_type, main_view_only=self.main_view_only, beast_anchor=anchored,
            )],
            outputs=[libero_policy.LiberoOutputs()],
        )

        # One additional data transform: pi0 models are trained on delta actions (relative to the first
        # state in each action chunk). IF your data has ``absolute`` actions (e.g. target joint angles)
        # you can uncomment the following line to convert the actions to delta actions. The only exception
        # is for the gripper actions which are always absolute.
        # In the example below, we would apply the delta conversion to the first 6 actions (joints) and
        # leave the 7th action (gripper) unchanged, i.e. absolute.
        # In Libero, the raw actions in the dataset are already delta actions, so we *do not* need to
        # apply a separate delta conversion (that's why it's commented out). Choose whether to apply this
        # transform based on whether your dataset uses ``absolute`` or ``delta`` actions out of the box.

        # LIBERO already represents actions as deltas, but we have some old Pi0 checkpoints that are trained with this
        # extra delta transform.
        if self.extra_delta_transform:
            delta_action_mask = _transforms.make_bool_mask(6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        # Model transforms include things like tokenizing the prompt and action targets
        # You do not need to change anything here for your own dataset.
        model_transforms = ModelTransformFactory()(model_config)
        if anchored:
            model_transforms = model_transforms.push(inputs=[libero_policy.SplitBeastHistory(model_config.action_horizon)])

        # We return all data transforms for training and inference. No need to change anything here.
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotLiberoJointDataConfig(DataConfigFactory):
    """Load the two supervised fields from the 20 Hz LIBERO state8 dataset."""

    tolerance_trajectory_action_loss_weight: float = 1.0
    main_view_only: bool = False

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        if model_config.action_dim != 32:
            raise ValueError("LIBERO joint13 requires the pretrained 32-D interface; normalize13 then pad32")
        base = self.create_base_config(assets_dirs, model_config)
        if base.norm_stats is not None:
            for field in ("mean", "std", "q01", "q99"):
                values = getattr(base.norm_stats["actions"], field)
                if values is not None and values.shape != (13,):
                    raise ValueError(f"Recompute joint13 normalization: actions.{field} must be shape13")

        repack = _transforms.RepackTransform({
            "observation/image": "image",
            **({} if self.main_view_only else {"observation/wrist_image": "wrist_image"}),
            "observation/state": "state",
            "actions": "actions",
            "prompt": "prompt",
            "rotation_tolerance": "rotation_tolerance",
            "trajectory_is_tolerance": "trajectory_is_tolerance",
        })
        return dataclasses.replace(
            base,
            repack_transforms=_transforms.Group(inputs=[repack]),
            data_transforms=_transforms.Group(
                inputs=[libero_joint_policy.LiberoJointInputs(
                    model_config.model_type, self.tolerance_trajectory_action_loss_weight,
                    main_view_only=self.main_view_only
                )],
                outputs=[libero_joint_policy.LiberoJointOutputs()],
            ),
            model_transforms=ModelTransformFactory()(model_config),
            action_sequence_keys=("actions", "rotation_tolerance"),
            source_schema=_libero_joint_dataset.SOURCE_SCHEMA,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotFrankaMujocoDataConfig(DataConfigFactory):
    """Transforms for TaskTol-VLA Franka MuJoCo data converted to LeRobot."""

    joint_task_tolerance: bool = False
    # Multiplier applied only to the seven physical-action loss dimensions for
    # samples labeled as tolerance trajectories. Exposed as a data CLI option.
    tolerance_trajectory_action_loss_weight: float = 1.0

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        if getattr(model_config, "tolerance_tokens", False) and not self.joint_task_tolerance:
            raise ValueError("Tolerance tokens require rotation_tolerance labels from joint_task_tolerance data")
        if self.tolerance_trajectory_action_loss_weight < 0:
            raise ValueError("tolerance_trajectory_action_loss_weight must be non-negative")
        if model_config.action_dim != franka_mujoco_policy.MODEL_ACTION_DIM:
            raise ValueError("Franka MuJoCo requires the pretrained 32-D model interface; pad the effective targets to 32.")
        base_config = self.create_base_config(assets_dirs, model_config)
        if self.joint_task_tolerance and base_config.norm_stats is not None:
            action_stats = base_config.norm_stats["actions"]
            for field in ("mean", "std", "q01", "q99"):
                values = getattr(action_stats, field)
                if values is not None and values.shape != (franka_mujoco_policy.JOINT_ACTION_DIM,):
                    raise ValueError(
                        f"Joint action normalization {field} must have shape "
                        f"({franka_mujoco_policy.JOINT_ACTION_DIM},), got {values.shape}. "
                        "Recompute normalization statistics for the 7+6 dataset."
                    )
        repack_structure = {
            "observation/image": "image",
            "observation/wrist_image": "wrist_image",
            "observation/state": "state",
            "actions": "actions",
            "prompt": "prompt",
        }
        if self.tolerance_trajectory_action_loss_weight != 1.0:
            repack_structure["trajectory_is_tolerance"] = "trajectory_is_tolerance"
        if self.joint_task_tolerance:
            repack_structure["rotation_tolerance"] = "rotation_tolerance"
        repack_transform = _transforms.Group(inputs=[_transforms.RepackTransform(repack_structure)])
        data_transforms = _transforms.Group(
            inputs=[
                franka_mujoco_policy.FrankaMujocoInputs(
                    model_type=model_config.model_type,
                    joint_task_tolerance=self.joint_task_tolerance,
                    tolerance_trajectory_action_loss_weight=self.tolerance_trajectory_action_loss_weight,
                )
            ],
            outputs=[franka_mujoco_policy.FrankaMujocoOutputs(joint_task_tolerance=self.joint_task_tolerance)],
        )
        return dataclasses.replace(
            base_config,
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=ModelTransformFactory()(model_config),
            action_sequence_keys=("actions", "rotation_tolerance") if self.joint_task_tolerance else ("actions",),
            source_schema=_franka_dataset.SOURCE_SCHEMA,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotTaskTolRealDataConfig(LeRobotFrankaMujocoDataConfig):
    """Read the labeled real export with either action-only or joint supervision."""

    joint_task_tolerance: bool = True

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        config = super().create(assets_dirs, model_config)
        if not self.joint_task_tolerance and config.norm_stats is not None:
            action_stats = config.norm_stats["actions"]
            for field in ("mean", "std", "q01", "q99"):
                values = getattr(action_stats, field)
                if values is not None and values.shape != (franka_mujoco_policy.ACTION_DIM,):
                    raise ValueError(f"Real TaskTol action-only normalization {field} must have shape (7,), got {values.shape}")
        return dataclasses.replace(config, source_schema=_tasktol_real_dataset.SOURCE_SCHEMA)


@dataclasses.dataclass(frozen=True)
class RLDSDroidDataConfig(DataConfigFactory):
    """
    Config for training on DROID, using RLDS data format (for efficient training on larger datasets).
    """

    rlds_data_dir: str | None = None
    action_space: droid_rlds_dataset.DroidActionSpace | None = None

    # Filtering options. Can pass a path to a dictionary that maps episodes to timestep ranges
    # to tuples denoting ranges of time steps to keep (start, end). Episodes are uniquely identified with
    # f"{recording_folderpath}--{file_path}", both of which are present in the RLDS episode metadata.

    # List of datasets to sample from: name, version, weight, and optionally filter_dict_path
    datasets: Sequence[droid_rlds_dataset.RLDSDataset] = (
        droid_rlds_dataset.RLDSDataset(
            name="droid",
            version="1.0.1",
            weight=1.0,
            filter_dict_path="gs://openpi-assets/droid/droid_sample_ranges_v1_0_1.json",
        ),
    )

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/exterior_image_1_left": "observation/image",
                        "observation/wrist_image_left": "observation/wrist_image",
                        "observation/joint_position": "observation/joint_position",
                        "observation/gripper_position": "observation/gripper_position",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )

        data_transforms = _transforms.Group(
            inputs=[droid_policy.DroidInputs(model_type=model_config.model_type)],
            outputs=[droid_policy.DroidOutputs()],
        )

        if self.action_space == droid_rlds_dataset.DroidActionSpace.JOINT_POSITION:
            # Data loader returns absolute joint position actions -- convert to delta actions for training.
            delta_action_mask = _transforms.make_bool_mask(7, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        model_transforms = ModelTransformFactory()(model_config)

        assert self.rlds_data_dir is not None, "Need to set rlds data dir for RLDS data loader."

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            rlds_data_dir=self.rlds_data_dir,
            action_space=self.action_space,
            datasets=self.datasets,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotDROIDDataConfig(DataConfigFactory):
    """
    Example data config for custom DROID dataset in LeRobot format.
    To convert your custom DROID dataset (<10s of hours) to LeRobot format, see examples/droid/convert_droid_data_to_lerobot.py
    """

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/exterior_image_1_left": "exterior_image_1_left",
                        "observation/exterior_image_2_left": "exterior_image_2_left",
                        "observation/wrist_image_left": "wrist_image_left",
                        "observation/joint_position": "joint_position",
                        "observation/gripper_position": "gripper_position",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )
        # We assume joint *velocity* actions, so we should *not* apply an additional delta transform.
        data_transforms = _transforms.Group(
            inputs=[droid_policy.DroidInputs(model_type=model_config.model_type)],
            outputs=[droid_policy.DroidOutputs()],
        )
        model_transforms = ModelTransformFactory()(model_config)

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )


@dataclasses.dataclass(frozen=True)
class ValidationDatasetConfig:
    name: str
    repo_id: str
    lerobot_dataset_root: str | None = None
    hf_datasets_cache_dir: str | None = None
    lerobot_arrow_cache_dir: str | None = None

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", self.name):
            raise ValueError("Validation dataset names must contain only letters, digits, underscores, or hyphens.")
        if not self.repo_id.strip():
            raise ValueError("Validation dataset repo_id must not be empty.")


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    # Name of the config. Must be unique. Will be used to reference this config.
    name: tyro.conf.Suppress[str]
    # Project name.
    project_name: str = "openpi"
    # Experiment name. Will be used to name the metadata and checkpoint directories.
    exp_name: str = tyro.MISSING

    # Defines the model config. Some attributes (action_dim, action_horizon, and max_token_len) are shared by all models
    # -- see BaseModelConfig. Specific model implementations (e.g., Pi0Config) inherit from BaseModelConfig and may
    # define additional attributes.
    model: _model.BaseModelConfig = dataclasses.field(default_factory=pi0_config.Pi0Config)

    # A weight loader can optionally load (possibly partial) weights from disk after the model is initialized.
    weight_loader: weight_loaders.WeightLoader = dataclasses.field(default_factory=weight_loaders.NoOpWeightLoader)

    # Optional path to a PyTorch checkpoint to load weights from.
    pytorch_weight_path: str | None = None

    # Precision for PyTorch training.
    pytorch_training_precision: Literal["bfloat16", "float32"] = "bfloat16"

    lr_schedule: _optimizer.LRScheduleConfig = dataclasses.field(default_factory=_optimizer.CosineDecaySchedule)
    optimizer: _optimizer.OptimizerConfig = dataclasses.field(default_factory=_optimizer.AdamW)
    ema_decay: float | None = 0.99

    # Specifies which weights should be frozen.
    freeze_filter: tyro.conf.Suppress[Filter] = dataclasses.field(default_factory=nnx.Nothing)

    # Determines the data to be trained on.
    data: DataConfigFactory = dataclasses.field(default_factory=FakeDataConfig)

    # Zero to two separate LeRobot datasets for JAX loss validation. Both use the
    # training data transforms and normalization statistics. A slot is disabled
    # when its repo_id is None; names remain stable when another slot is enabled.
    validation_name: str = "val1"
    validation_repo_id: str | None = None
    validation_lerobot_dataset_root: str | None = None
    validation_hf_datasets_cache_dir: str | None = None
    validation_lerobot_arrow_cache_dir: str | None = None
    validation2_name: str = "val2"
    validation2_repo_id: str | None = None
    validation2_lerobot_dataset_root: str | None = None
    validation2_hf_datasets_cache_dir: str | None = None
    validation2_lerobot_arrow_cache_dir: str | None = None
    # Per-dataset validation sample budget in units of training batches; actual validation batch
    # count adjusts with validation_batch_size_factor to cover roughly the same examples.
    validation_num_batches: int = 16
    # Validation batch size is this multiple of the training batch size.
    validation_batch_size_factor: float = 2.5

    # Base directory for config assets (e.g., norm stats).
    assets_base_dir: str = "./assets"
    # Base directory for checkpoints.
    checkpoint_base_dir: str = "./checkpoints"

    # Random seed that will be used by random generators during training.
    seed: int = 42
    # Global batch size.
    batch_size: int = 32
    # Number of workers to use for the data loader. Increasing this number will speed up data loading but
    # will increase memory and CPU usage.
    num_workers: int = 2
    # Number of train steps (batches) to run.
    num_train_steps: int = 30_000

    tolerance_flow_alignment: bool = False
    # Sample both trajectory classes with replacement at a fixed cumulative ratio.
    tolerance_balanced_sampling: bool = False
    tolerance_sample_percent: int = 50
    # Sequential forward/backward passes per effective alignment batch.
    alignment_microbatches: int = 1
    gradient_accumulation_steps: int = 1

    # How often (in steps) to log training metrics.
    log_interval: int = 100
    # How often (in steps) to save checkpoints.
    save_interval: int = 1000
    # If set, any existing checkpoints matching step % keep_period == 0 will not be deleted.
    keep_period: int | None = 5000

    # If true, will overwrite the checkpoint directory if it already exists.
    overwrite: bool = False
    # If true, will resume training from the last checkpoint.
    resume: bool = False

    # If true, will enable SwanLab logging.
    swanlab_enabled: bool = True
    # None lets the SwanLab SDK use SWANLAB_MODE (online by default).
    swanlab_mode: Literal["online", "offline", "local", "disabled"] | None = None
    swanlab_workspace: str | None = None
    # None uses SWANLAB_LOG_DIR, or ./swanlog when the environment variable is unset.
    swanlab_log_dir: str | None = None

    # Used to pass metadata to the policy server.
    policy_metadata: dict[str, Any] | None = None

    # If the value is greater than 1, FSDP will be enabled and shard across number of specified devices; overall
    # device memory will be reduced but training could potentially be slower.
    # eg. if total device is 4 and fsdp devices is 2; then the model will shard to 2 devices and run
    # data parallel between 2 groups of devices.
    fsdp_devices: int = 1
    # When set, JAX training requires exactly this many visible devices.
    expected_device_count: int | None = None

    @property
    def assets_dirs(self) -> pathlib.Path:
        """Get the assets directory for this config."""
        return (pathlib.Path(self.assets_base_dir) / self.name).resolve()

    @property
    def checkpoint_dir(self) -> pathlib.Path:
        """Get the checkpoint directory for this config."""
        if not self.exp_name:
            raise ValueError("--exp_name must be set")
        return (pathlib.Path(self.checkpoint_base_dir) / self.name / self.exp_name).resolve()

    @property
    def trainable_filter(self) -> nnx.filterlib.Filter:
        """Get the filter for the trainable parameters."""
        return nnx.All(nnx.Param, nnx.Not(self.freeze_filter))

    @property
    def validation_datasets(self) -> tuple[ValidationDatasetConfig, ...]:
        """Return enabled validation slots in their configured order."""
        datasets = []
        for prefix in ("validation", "validation2"):
            repo_id = getattr(self, f"{prefix}_repo_id")
            paths = {
                field: getattr(self, f"{prefix}_{field}")
                for field in ("lerobot_dataset_root", "hf_datasets_cache_dir", "lerobot_arrow_cache_dir")
            }
            if repo_id is None:
                if any(path is not None for path in paths.values()):
                    raise ValueError(f"{prefix}_repo_id is required when {prefix} dataset paths are set.")
                continue
            datasets.append(ValidationDatasetConfig(name=getattr(self, f"{prefix}_name"), repo_id=repo_id, **paths))
        return tuple(datasets)

    def __post_init__(self) -> None:
        if self.resume and self.overwrite:
            raise ValueError("Cannot resume and overwrite at the same time.")
        if self.gradient_accumulation_steps < 1 or self.batch_size % self.gradient_accumulation_steps:
            raise ValueError("Gradient accumulation must divide the global batch size.")
        if self.tolerance_flow_alignment and self.gradient_accumulation_steps != 1:
            raise ValueError("Flow alignment uses alignment_microbatches.")
        if not self.tolerance_balanced_sampling and self.tolerance_sample_percent != 50:
            raise ValueError("A custom tolerance percentage requires tolerance-balanced sampling.")
        if self.tolerance_balanced_sampling:
            if type(self.tolerance_sample_percent) is not int or not 0 < self.tolerance_sample_percent < 100:
                raise ValueError("tolerance_sample_percent must be an integer from 1 to 99.")
            if self.tolerance_flow_alignment:
                raise ValueError("Tolerance-balanced sampling and flow alignment are mutually exclusive.")
            groups = getattr(self.model, "action_loss_groups", None) or ()
            joint13 = (
                (
                    isinstance(self.data, LeRobotLiberoJointDataConfig)
                    or (isinstance(self.data, LeRobotFrankaMujocoDataConfig) and self.data.joint_task_tolerance)
                )
                and (
                    tuple(group[:3] for group in groups) == (("action", 0, 7), ("rotation_tolerance", 7, 13))
                    or (
                        groups == (("joint13", 0, 13, 1.0),)
                        and isinstance(self.data, LeRobotFrankaMujocoDataConfig)
                        and self.data.tolerance_trajectory_action_loss_weight == 1.0
                    )
                )
            )
            if not (getattr(self.model, "tolerance_tokens", False) or joint13):
                raise ValueError("Tolerance-balanced sampling requires tolerance tokens or Joint13 labels.")
            if self.batch_size % 2:
                raise ValueError("Tolerance-balanced sampling requires an even batch size.")
        if self.expected_device_count is not None and self.expected_device_count < 1:
            raise ValueError("expected_device_count must be positive")
        if self.validation_num_batches < 1:
            raise ValueError("validation_num_batches must be positive.")
        if not (math.isfinite(self.validation_batch_size_factor) and self.validation_batch_size_factor > 0):
            raise ValueError("validation_batch_size_factor must be finite and positive.")
        names = [dataset.name for dataset in self.validation_datasets]
        if len(names) != len(set(names)):
            raise ValueError("Validation dataset names must be unique.")


# Use `get_config` if you need to get a config by name in your code.
_CONFIGS = [
    #
    # Inference Aloha configs.
    #
    TrainConfig(
        name="pi0_aloha",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    TrainConfig(
        name="pi05_aloha",
        model=pi0_config.Pi0Config(pi05=True),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    TrainConfig(
        name="pi0_aloha_towel",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
            default_prompt="fold the towel",
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    TrainConfig(
        name="pi0_aloha_tupperware",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
            default_prompt="open the tupperware and put the food on the plate",
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    #
    # Inference DROID configs.
    #
    TrainConfig(
        name="pi0_droid",
        model=pi0_config.Pi0Config(action_horizon=10),
        data=SimpleDataConfig(
            assets=AssetsConfig(asset_id="droid"),
            data_transforms=lambda model: _transforms.Group(
                inputs=[droid_policy.DroidInputs(model_type=ModelType.PI0)],
                outputs=[droid_policy.DroidOutputs()],
            ),
            base_config=DataConfig(
                prompt_from_task=True,
            ),
        ),
    ),
    TrainConfig(
        name="pi0_fast_droid",
        model=pi0_fast.Pi0FASTConfig(action_dim=8, action_horizon=10),
        data=SimpleDataConfig(
            assets=AssetsConfig(asset_id="droid"),
            data_transforms=lambda model: _transforms.Group(
                inputs=[droid_policy.DroidInputs(model_type=ModelType.PI0_FAST)],
                outputs=[droid_policy.DroidOutputs()],
            ),
            base_config=DataConfig(
                prompt_from_task=True,
            ),
        ),
    ),
    TrainConfig(
        name="pi05_droid",
        model=pi0_config.Pi0Config(action_horizon=15, pi05=True),
        data=SimpleDataConfig(
            assets=AssetsConfig(asset_id="droid"),
            data_transforms=lambda model: _transforms.Group(
                inputs=[droid_policy.DroidInputs(model_type=ModelType.PI05)],
                outputs=[droid_policy.DroidOutputs()],
            ),
            base_config=DataConfig(
                prompt_from_task=True,
            ),
        ),
    ),
    #
    # Fine-tuning Libero configs.
    #
    # These train configs define the hyperparameters for fine-tuning the base model on your own dataset.
    # They are used to define key elements like the dataset you are training on, the base checkpoint you
    # are using, and other hyperparameters like how many training steps to run or what learning rate to use.
    # For your own dataset, you can copy this class and modify the dataset name, and data transforms based on
    # the comments below.
    TrainConfig(
        # Change the name to reflect your model and dataset.
        name="pi0_libero",
        # Here you define the model config -- In this example we use pi0 as the model
        # architecture and perform *full* finetuning. in the examples below we show how to modify
        # this to perform *low-memory* (LORA) finetuning and use pi0-FAST as an alternative architecture.
        model=pi0_config.Pi0Config(),
        # Here you define the dataset you are training on. In this example we use the Libero
        # dataset. For your own dataset, you can change the repo_id to point to your dataset.
        # Also modify the DataConfig to use the new config you made for your dataset above.
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(
                # This flag determines whether we load the prompt (i.e. the task instruction) from the
                # ``task`` field in the LeRobot dataset. If set to True, the prompt will show up in
                # a field called ``prompt`` in the input dict. The recommended setting is True.
                prompt_from_task=True,
            ),
            extra_delta_transform=True,
        ),
        # Here you define which pre-trained checkpoint you want to load to initialize the model.
        # This should match the model config you chose above -- i.e. in this case we use the pi0 base model.
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        # Below you can define other hyperparameters like the learning rate, number of training steps, etc.
        # Check the base TrainConfig class for a full list of available hyperparameters.
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi0_libero_low_mem_finetune",
        # Here is an example of loading a pi0 model for LoRA fine-tuning.
        model=pi0_config.Pi0Config(paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"),
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=True,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=30_000,
        # The freeze filter defines which parameters should be frozen during training.
        # We have a convenience function in the model config that returns the default freeze filter
        # for the given model config for LoRA finetuning. Just make sure it matches the model config
        # you chose above.
        freeze_filter=pi0_config.Pi0Config(
            paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
        ).get_freeze_filter(),
        # Turn off EMA for LoRA finetuning.
        ema_decay=None,
    ),
    TrainConfig(
        name="pi0_fast_libero",
        # Here is an example of loading a pi0-FAST model for full finetuning.
        # Modify action_dim and action_horizon to match your dataset (action horizon is equal to
        # the desired action chunk length).
        # The max_token_len is the maximum number of (non-image) tokens the model can handle.
        # This includes the tokenized prompt, proprioceptive state, and (FAST-tokenized) action tokens.
        # Choosing this value too small may chop off tokens at the end of your sequence (the code will throw
        # a warning), while choosing it too large will waste memory (since we pad each batch element to the
        # max_token_len). A good rule of thumb is to use approx 180 for single-arm robots, and approx 250 for
        # two-arm robots. Generally, err on the lower side here first, and potentially increase the value if
        # you see many warnings being thrown during training.
        model=pi0_fast.Pi0FASTConfig(action_dim=7, action_horizon=10, max_token_len=180),
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=True,
        ),
        # Note that we load the pi0-FAST base model checkpoint here.
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_fast_base/params"),
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi0_fast_libero_low_mem_finetune",
        # Here is an example of loading a pi0-FAST model for LoRA finetuning.
        # For setting action_dim, action_horizon, and max_token_len, see the comments above.
        model=pi0_fast.Pi0FASTConfig(
            action_dim=7, action_horizon=10, max_token_len=180, paligemma_variant="gemma_2b_lora"
        ),
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=True,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_fast_base/params"),
        num_train_steps=30_000,
        # Again, make sure to match the model config above when extracting the freeze filter
        # that specifies which parameters should be frozen during LoRA finetuning.
        freeze_filter=pi0_fast.Pi0FASTConfig(
            action_dim=7, action_horizon=10, max_token_len=180, paligemma_variant="gemma_2b_lora"
        ).get_freeze_filter(),
        # Turn off EMA for LoRA finetuning.
        ema_decay=None,
    ),
    TrainConfig(
        name="pi05_libero",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=10, discrete_state_input=False),
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
        ),
        batch_size=256,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=30_000,
    ),
    # Legacy real-Franka checkpoints, including franka_lora_v2/20000.
    TrainConfig(
        name="pi05_franka_lora",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=10,
            discrete_state_input=False,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        ),
        data=LeRobotLiberoDataConfig(
            repo_id="caozilin/my_franka_dataset",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
        ),
        batch_size=24,
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=30_000,
        save_interval=1000,
        keep_period=5000,
        fsdp_devices=1,
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        ).get_freeze_filter(),
        ema_decay=None,
    ),
    TrainConfig(
        name="pi05_libero_reconstructed_nostate_6gpu_bs72",
        # Original Pi05 architecture with LoRA, initialized from pi05_base.
        model=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=10,
            discrete_state_input=False,
            max_token_len=48,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        ),
        data=LeRobotLiberoDataConfig(
            repo_id="caozilin/libero_reconstructed_full_20261101",
            base_config=DataConfig(prompt_from_task=True),
            # Reconstructed actions are already physical Cartesian deltas.
            extra_delta_transform=False,
        ),
        batch_size=72,  # Six GPUs, 12 examples per GPU, with two-way FSDP.
        num_workers=8,
        num_train_steps=10_000,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=333,
            peak_lr=5e-5,
            decay_steps=10_000,
            decay_lr=5e-6,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=None,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=10,
            discrete_state_input=False,
            max_token_len=48,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        ).get_freeze_filter(),
        fsdp_devices=2,
        log_interval=10,
        save_interval=2_000,
        keep_period=2_000,
        swanlab_enabled=True,
        swanlab_mode="online",
    ),
    TrainConfig(
        name="pi05_franka_mujoco",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=16,
            discrete_state_input=False,
            max_token_len=48,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        ),
        data=LeRobotFrankaMujocoDataConfig(
            repo_id="caozilin/franka_mujoco",
            base_config=DataConfig(prompt_from_task=True),
        ),
        batch_size=24,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=5e-5,
            decay_steps=30_000,
            decay_lr=5e-6,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=16,
            discrete_state_input=False,
            max_token_len=48,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        ).get_freeze_filter(),
        ema_decay=None,
        num_train_steps=50_000,
        save_interval=1_000,
        keep_period=5_000,
        fsdp_devices=1,
    ),
    TrainConfig(
        name="pi05_franka_mujoco_joint32",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_dim=32,
            action_horizon=16,
            discrete_state_input=False,
            max_token_len=48,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_loss_groups=(
                ("action", 0, 7, 1.0),
                ("rotation_tolerance", 7, 13, 0.5),
            ),
        ),
        data=LeRobotFrankaMujocoDataConfig(
            repo_id="caozilin/franka_mujoco",
            # Statistics cover the 13 effective targets, before padding to 32.
            assets=AssetsConfig(assets_dir="./assets/pi05_franka_mujoco_joint13"),
            base_config=DataConfig(prompt_from_task=True),
            joint_task_tolerance=True,
        ),
        batch_size=24,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=5e-5,
            decay_steps=30_000,
            decay_lr=5e-6,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "gs://openpi-assets/checkpoints/pi05_base/params",
        ),
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=16,
            discrete_state_input=False,
            max_token_len=48,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        ).get_freeze_filter(),
        ema_decay=None,
        num_train_steps=50_000,
        save_interval=1_000,
        keep_period=5_000,
        fsdp_devices=1,
    ),
    TrainConfig(
        name="pi05_franka_mujoco_joint32_state",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_dim=32,
            action_horizon=16,
            discrete_state_input=True,
            max_token_len=64,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            action_loss_groups=(
                ("action", 0, 7, 1.0),
                ("rotation_tolerance", 7, 13, 0.5),
            ),
        ),
        data=LeRobotFrankaMujocoDataConfig(
            repo_id="caozilin/franka_mujoco",
            # Reuse the same 7-D state and 13-D action normalization stats as
            # the joint32 configuration; padding happens after normalization.
            assets=AssetsConfig(assets_dir="./assets/pi05_franka_mujoco_joint13"),
            base_config=DataConfig(prompt_from_task=True),
            joint_task_tolerance=True,
        ),
        batch_size=24,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=5e-5,
            decay_steps=30_000,
            decay_lr=5e-6,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "gs://openpi-assets/checkpoints/pi05_base/params",
        ),
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=16,
            discrete_state_input=True,
            max_token_len=64,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        ).get_freeze_filter(),
        ema_decay=None,
        num_train_steps=50_000,
        save_interval=1_000,
        keep_period=5_000,
        fsdp_devices=1,
    ),
    #
    # Fine-tuning Aloha configs.
    #
    # This is a test config that is used to illustate how train on a custom LeRobot dataset.
    # For instructions on how to convert and train on your own Aloha dataset see examples/aloha_real/README.md
    TrainConfig(
        name="pi0_aloha_pen_uncap",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            repo_id="physical-intelligence/aloha_pen_uncap_diverse",
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi0_base/assets",
                asset_id="trossen",
            ),
            default_prompt="uncap the pen",
            repack_transforms=_transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "images": {
                                "cam_high": "observation.images.cam_high",
                                "cam_left_wrist": "observation.images.cam_left_wrist",
                                "cam_right_wrist": "observation.images.cam_right_wrist",
                            },
                            "state": "observation.state",
                            "actions": "action",
                        }
                    )
                ]
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=20_000,
    ),
    TrainConfig(
        name="pi05_aloha_pen_uncap",
        model=pi0_config.Pi0Config(pi05=True),
        data=LeRobotAlohaDataConfig(
            repo_id="physical-intelligence/aloha_pen_uncap_diverse",
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_base/assets",
                asset_id="trossen",
            ),
            default_prompt="uncap the pen",
            repack_transforms=_transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "images": {
                                "cam_high": "observation.images.cam_high",
                                "cam_left_wrist": "observation.images.cam_left_wrist",
                                "cam_right_wrist": "observation.images.cam_right_wrist",
                            },
                            "state": "observation.state",
                            "actions": "action",
                        }
                    )
                ]
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        num_train_steps=20_000,
        batch_size=64,
    ),
    #
    # Fine-tuning DROID configs.
    #
    TrainConfig(
        # This config is for fine-tuning pi0-FAST-base on the *full* DROID dataset.
        # We use RLDS data loading to make training on this large dataset tractable.
        # For fine-tuning on your own DROID dataset, see below.
        name="pi0_fast_full_droid_finetune",
        model=pi0_fast.Pi0FASTConfig(
            action_dim=8,
            action_horizon=16,
            max_token_len=180,
        ),
        data=RLDSDroidDataConfig(
            repo_id="droid",
            # Set this to the path to your DROID RLDS dataset (the parent directory of the `droid` directory).
            rlds_data_dir="<path_to_droid_rlds_dataset>",
            action_space=droid_rlds_dataset.DroidActionSpace.JOINT_POSITION,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_fast_base/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        num_train_steps=100_000,  # 100k steps should be sufficient, takes ~2 days on 8x H100s
        batch_size=256,
        log_interval=100,
        save_interval=5000,
        keep_period=20_000,
        num_workers=0,  # Important: RLDS DataLoader requires num_workers=0, handles multi-processing internally
    ),
    TrainConfig(
        # This config is for fine-tuning pi05 on the *full* DROID dataset.
        # We use RLDS data loading to make training on this large dataset tractable.
        # For fine-tuning on your own DROID dataset, see below.
        name="pi05_full_droid_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_dim=32,
            action_horizon=16,
        ),
        data=RLDSDroidDataConfig(
            repo_id="droid",
            # Set this to the path to your DROID RLDS dataset (the parent directory of the `droid` directory).
            rlds_data_dir="/mnt/pi-data/kevin",
            action_space=droid_rlds_dataset.DroidActionSpace.JOINT_POSITION,
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_base/assets/",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        num_train_steps=100_000,
        batch_size=256,
        log_interval=100,
        save_interval=5000,
        keep_period=10_000,
        num_workers=0,  # Important: RLDS DataLoader requires num_workers=0, handles multi-processing internally
    ),
    TrainConfig(
        # This config is for fine-tuning pi05-DROID on a custom (smaller) DROID dataset.
        # Here, we use LeRobot data format (like for all other fine-tuning examples)
        # To convert your custom DROID dataset (<10s of hours) to LeRobot format, see examples/droid/convert_droid_data_to_lerobot.py
        name="pi05_droid_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_dim=32,  # pi05 is trained with 32-dim actions
            action_horizon=16,
        ),
        data=LeRobotDROIDDataConfig(
            # Replace with your custom DROID LeRobot dataset repo id.
            repo_id="your_hf_username/my_droid_dataset",
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(
                # Important: reuse the original DROID norm stats during fine-tuning!
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=32,
    ),
    #
    # ALOHA Sim configs. This config is used to demonstrate how to train on a simple simulated environment.
    #
    TrainConfig(
        name="pi0_aloha_sim",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            repo_id="lerobot/aloha_sim_transfer_cube_human",
            default_prompt="Transfer cube",
            use_delta_joint_actions=False,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=20_000,
    ),
    #
    # Debugging configs.
    #
    TrainConfig(
        name="debug",
        data=FakeDataConfig(),
        batch_size=2,
        model=pi0_config.Pi0Config(paligemma_variant="dummy", action_expert_variant="dummy"),
        save_interval=100,
        overwrite=True,
        exp_name="debug",
        num_train_steps=10,
        swanlab_enabled=False,
    ),
    TrainConfig(
        name="debug_restore",
        data=FakeDataConfig(),
        batch_size=2,
        model=pi0_config.Pi0Config(paligemma_variant="dummy", action_expert_variant="dummy"),
        weight_loader=weight_loaders.CheckpointWeightLoader("./checkpoints/debug/debug/9/params"),
        overwrite=True,
        exp_name="debug",
        num_train_steps=10,
        swanlab_enabled=False,
    ),
    TrainConfig(
        name="debug_pi05",
        model=pi0_config.Pi0Config(pi05=True, paligemma_variant="dummy", action_expert_variant="dummy"),
        data=FakeDataConfig(),
        batch_size=2,
        num_train_steps=10,
        overwrite=True,
        exp_name="debug_pi05",
        swanlab_enabled=False,
    ),
    # RoboArena & PolaRiS configs.
    *roboarena_config.get_roboarena_configs(),
    *polaris_config.get_polaris_configs(),
]

# Action-only baseline: retain pretrained projections, use the official Pi05
# discrete-state path, and supervise only the seven physical action channels.
# Seven-GPU run: 12 examples per device, with a fresh warmup/cosine schedule.
_FRANKA_ACTION7_BASE = next(config for config in _CONFIGS if config.name == "pi05_franka_mujoco")
_FRANKA_ACTION7_STATE_MODEL = dataclasses.replace(
    _FRANKA_ACTION7_BASE.model,
    action_dim=32,
    discrete_state_input=True,
    max_token_len=200,
    action_loss_groups=(("action", 0, 7, 1.0),),
)
_CONFIGS.append(
    dataclasses.replace(
        _FRANKA_ACTION7_BASE,
        name="pi05_franka_mujoco_state_action7_lora",
        project_name="openpi-tasktol",
        model=_FRANKA_ACTION7_STATE_MODEL,
        freeze_filter=_FRANKA_ACTION7_STATE_MODEL.get_freeze_filter(),
        data=dataclasses.replace(
            _FRANKA_ACTION7_BASE.data,
            repo_id="caozilin/franka_100_nominal",
            assets=AssetsConfig(assets_dir="./assets/pi05_franka_mujoco_state_action7"),
            joint_task_tolerance=False,
            tolerance_trajectory_action_loss_weight=1.0,
        ),
        batch_size=84,
        num_train_steps=15_000,
        num_workers=8,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=5e-5,
            decay_steps=15_000,
            decay_lr=5e-6,
        ),
        log_interval=10,
        save_interval=1_500,
        keep_period=1_500,
        swanlab_mode="online",
    )
)

# Batch-size comparison; retain every optimization/model/data setting above.
# A separate wall-clock supervisor stops the short experiment after 15 minutes.
_FRANKA_STATE_ACTION7_BASE = next(
    config for config in _CONFIGS if config.name == "pi05_franka_mujoco_state_action7_lora"
)
_CONFIGS.append(
    dataclasses.replace(
        _FRANKA_STATE_ACTION7_BASE,
        name="pi05_franka_mujoco_state_action7_lora_bs24_6gpu",
        batch_size=24,
    )
)
_CONFIGS.extend(
    dataclasses.replace(
        _FRANKA_STATE_ACTION7_BASE,
        name=f"pi05_franka_mujoco_state_action7_lora_bs24_{devices}gpu",
        batch_size=24,
    )
    for devices in (3, 2)
)

# Keep the pretrained 32-D model interface and 13-D effective-target statistics.
# The mix is prepared in the dataset; require its repo_id instead of guessing one.
_TASKTOL_JOINT32_BASE = next(config for config in _CONFIGS if config.name == "pi05_franka_mujoco_joint32")
_TASKTOL_REAL_TOKENS_BASE = dataclasses.replace(
    _TASKTOL_JOINT32_BASE,
    name="pi05_tasktol_real_tolerance_tokens",
    project_name="openpi-tasktol",
    model=dataclasses.replace(_TASKTOL_JOINT32_BASE.model, tolerance_tokens=True),
    data=LeRobotTaskTolRealDataConfig(
        repo_id=_tasktol_real_dataset.REPO_ID,
        lerobot_dataset_root=f"data/lerobot/{_tasktol_real_dataset.REPO_ID}",
        base_config=DataConfig(prompt_from_task=True),
    ),
)
_CONFIGS.append(_TASKTOL_REAL_TOKENS_BASE)

# Share the real dataset, initialization, training budget, and TTC curriculum.
_TASKTOL_REAL_TTC_5K = dataclasses.replace(
    _TASKTOL_REAL_TOKENS_BASE,
    model=dataclasses.replace(
        _TASKTOL_REAL_TOKENS_BASE.model,
        discrete_state_input=False,
        ttc=dataclasses.replace(_TASKTOL_REAL_TOKENS_BASE.model.ttc, enabled=True),
    ),
    batch_size=96,
    num_workers=8,
    num_train_steps=5_000,
    lr_schedule=_optimizer.CosineDecaySchedule(
        warmup_steps=0,
        peak_lr=5e-5,
        decay_steps=5_000,
        decay_lr=5e-6,
    ),
    log_interval=10,
    save_interval=1_000,
    keep_period=1_000,
    fsdp_devices=4,
    expected_device_count=4,
    swanlab_enabled=True,
    swanlab_mode="online",
    swanlab_workspace="caozilin",
)
_CONFIGS.extend(
    [
        dataclasses.replace(
            _TASKTOL_REAL_TTC_5K,
            name="pi05_tasktol_real_original_ttc_4gpu_bs96_5k",
            exp_name="TaskTol_real_original_ttc_4x4090_bs96_5k",
            model=dataclasses.replace(
                _TASKTOL_REAL_TTC_5K.model,
                tolerance_tokens=False,
                action_loss_groups=(("action", 0, 7, 1.0),),
            ),
            data=dataclasses.replace(_TASKTOL_REAL_TTC_5K.data, joint_task_tolerance=False),
        ),
        dataclasses.replace(
            _TASKTOL_REAL_TTC_5K,
            name="pi05_tasktol_real_tokens_ttc_4gpu_bs96_5k",
            exp_name="TaskTol_real_tokens_ttc_4x4090_bs96_5k",
        ),
    ]
)

_TASKTOL_REAL_16X20_REPO_ID = "caozilin/tasktol_16x20_nom"
for _variant in ("tokens", "original"):
    _previous = next(
        config for config in _CONFIGS if config.name == f"pi05_tasktol_real_{_variant}_ttc_4gpu_bs96_5k"
    )
    _CONFIGS.append(
        dataclasses.replace(
            _previous,
            name=f"pi05_tasktol_real_16x20_{_variant}_ttc_4gpu_bs96_15k",
            exp_name=f"TaskTol_real_16x20_{_variant}_ttc_4x4090_bs96_15k",
            data=dataclasses.replace(
                _previous.data,
                repo_id=_TASKTOL_REAL_16X20_REPO_ID,
                lerobot_dataset_root=f"data/lerobot/{_TASKTOL_REAL_16X20_REPO_ID}",
            ),
            num_train_steps=15_000,
            lr_schedule=dataclasses.replace(_previous.lr_schedule, decay_steps=15_000),
            save_interval=3_000,
            keep_period=3_000,
        )
    )

_CONFIGS.append(
    dataclasses.replace(
        _TASKTOL_JOINT32_BASE,
        name="pi05_tasktol_mix20_4xloss_7gpu_9k_joint32",
        project_name="openpi-tasktol",
        exp_name="TaskTol_mix20_4xloss_7gpu_bs84_9k_joint32",
        data=dataclasses.replace(
            _TASKTOL_JOINT32_BASE.data,
            repo_id=tyro.MISSING,
            assets=AssetsConfig(assets_dir="./assets/pi05_franka_mujoco_joint13"),
            tolerance_trajectory_action_loss_weight=4.0,
        ),
        batch_size=84,
        num_workers=8,
        num_train_steps=9_000,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=300,
            peak_lr=5e-5,
            decay_steps=9_000,
            decay_lr=5e-6,
        ),
        log_interval=10,
        save_interval=1_500,
        keep_period=1_500,
        fsdp_devices=1,
        validation_batch_size_factor=1.0,
        swanlab_enabled=True,
        swanlab_mode="online",
    )
)

# Paired long runs: original pretrained 32-D heads, state disabled, 3 x 12.
# Both start from pi05_base. Joint13 denotes the effective targets, not head size.
_NOMINAL40K_MODEL = dataclasses.replace(
    _FRANKA_ACTION7_BASE.model,
    action_dim=32,
    discrete_state_input=False,
    max_token_len=48,
    action_loss_groups=(("action", 0, 7, 1.0),),
)
_DUAL40K_COMMON = {
    "project_name": "openpi-tasktol",
    "batch_size": 36,
    "num_train_steps": 40_000,
    "num_workers": 8,
    "lr_schedule": _optimizer.CosineDecaySchedule(
        warmup_steps=1_000,
        peak_lr=5e-5,
        decay_steps=40_000,
        decay_lr=5e-6,
    ),
    "log_interval": 10,
    "save_interval": 5_000,
    "keep_period": 5_000,
    "fsdp_devices": 1,
    "resume": False,
    "overwrite": False,
    "swanlab_enabled": True,
    "swanlab_mode": "online",
}
_CONFIGS.extend(
    [
        dataclasses.replace(
            _FRANKA_ACTION7_BASE,
            name="pi05_franka_nominal100_action7_nostate_3gpu_bs36_40k",
            model=_NOMINAL40K_MODEL,
            freeze_filter=_NOMINAL40K_MODEL.get_freeze_filter(),
            data=dataclasses.replace(
                _FRANKA_ACTION7_BASE.data,
                repo_id="caozilin/franka_100_nominal",
                assets=AssetsConfig(assets_dir="./assets/pi05_franka_mujoco_state_action7"),
                joint_task_tolerance=False,
                tolerance_trajectory_action_loss_weight=1.0,
            ),
            **_DUAL40K_COMMON,
        ),
        dataclasses.replace(
            _TASKTOL_JOINT32_BASE,
            name="pi05_tasktol_mix20_joint32_nostate_4xloss_3gpu_bs36_40k",
            data=dataclasses.replace(
                _TASKTOL_JOINT32_BASE.data,
                repo_id="caozilin/franka_nominal80_tolerance20_potpost001_dsp16_20261027",
                tolerance_trajectory_action_loss_weight=4.0,
            ),
            **_DUAL40K_COMMON,
        ),
    ]
)

# Use the audited per-task 20% LIBERO mix with separate action and tolerance tokens.
_LIBERO_TASKMIX20_REPO_ID = "caozilin/libero_reconstructed_joint13_taskmix20_20261129"
_LIBERO_TASKMIX20_BASE = next(
    config for config in _CONFIGS if config.name == "pi05_libero_reconstructed_nostate_6gpu_bs72"
)
_LIBERO_TASKMIX20_TOKENS_MODEL = dataclasses.replace(
    _LIBERO_TASKMIX20_BASE.model,
    tolerance_tokens=True,
    action_loss_groups=(("action", 0, 7, 1.0), ("rotation_tolerance", 7, 13, 0.5)),
)
_CONFIGS.append(
    dataclasses.replace(
        _LIBERO_TASKMIX20_BASE,
        name="pi05_libero_taskmix20_tolerance_tokens",
        model=_LIBERO_TASKMIX20_TOKENS_MODEL,
        freeze_filter=_LIBERO_TASKMIX20_TOKENS_MODEL.get_freeze_filter(),
        data=LeRobotLiberoJointDataConfig(
            repo_id=_LIBERO_TASKMIX20_REPO_ID,
            lerobot_dataset_root=f"data/lerobot/{_LIBERO_TASKMIX20_REPO_ID}",
            base_config=DataConfig(prompt_from_task=True),
            tolerance_trajectory_action_loss_weight=4.0,
        ),
        fsdp_devices=1,
    )
)

_LIBERO_TASKMIX20_TOKEN_CONFIG = _CONFIGS[-1]
_CONFIGS.append(
    dataclasses.replace(
        _LIBERO_TASKMIX20_TOKEN_CONFIG,
        name="pi05_libero_taskmix20_tolerance_tokens_balanced",
        exp_name="libero_taskmix20_tolerance_tokens_balanced",
        data=dataclasses.replace(
            _LIBERO_TASKMIX20_TOKEN_CONFIG.data,
            tolerance_trajectory_action_loss_weight=1.0,
        ),
        tolerance_flow_alignment=False,
        tolerance_balanced_sampling=True,
    )
)

_PANDA_ALIGNMENT_REPO = "caozilin/panda_1204_tolerance_flow_alignment"
FLOW_ALIGNMENT_WARMUP_STEPS = 1000
_CONFIGS.append(
    dataclasses.replace(
        _TASKTOL_REAL_TTC_5K,
        name="pi05_panda_1204_tolerance_flow_alignment",
        exp_name="panda_1204_tolerance_flow_alignment",
        data=LeRobotFrankaMujocoDataConfig(
            repo_id=_PANDA_ALIGNMENT_REPO,
            lerobot_dataset_root=f"data/lerobot/{_PANDA_ALIGNMENT_REPO}",
            assets=AssetsConfig(assets_dir="data/panda_1204_tolerance_flow_alignment/normalization"),
            base_config=DataConfig(prompt_from_task=True),
            joint_task_tolerance=True,
            tolerance_trajectory_action_loss_weight=1.0,
        ),
        tolerance_flow_alignment=True,
        fsdp_devices=1,
        expected_device_count=4,
        batch_size=72,
        num_train_steps=15_000,
        lr_schedule=dataclasses.replace(_TASKTOL_REAL_TTC_5K.lr_schedule, decay_steps=15_000),
        save_interval=3_000,
        keep_period=3_000,
    )
)

_PANDA_ALIGNMENT_CONFIG = _CONFIGS[-1]
_PANDA_PHASE_END_FPS_REPO = "caozilin/panda_16x50_mix20_phase_end_fps_20261211"
_CONFIGS.append(
    dataclasses.replace(
        _PANDA_ALIGNMENT_CONFIG,
        name="pi05_panda_phase_end_fps_balanced_dp4_bs80",
        exp_name="panda_phase_end_fps_balanced_ttc_20261212",
        data=dataclasses.replace(
            _PANDA_ALIGNMENT_CONFIG.data,
            repo_id=_PANDA_PHASE_END_FPS_REPO,
            lerobot_dataset_root=f"data/lerobot/{_PANDA_PHASE_END_FPS_REPO}",
            assets=AssetsConfig(assets_dir="data/panda_phase_end_fps_balanced_20261212/normalization"),
        ),
        tolerance_flow_alignment=False,
        tolerance_balanced_sampling=True,
        batch_size=80,
    )
)
_CONFIGS.append(
    dataclasses.replace(
        _CONFIGS[-1],
        name="pi05_panda_joint13_balanced_dp2_bs96",
        exp_name="panda_joint13_balanced_20261215",
        model=dataclasses.replace(_PANDA_ALIGNMENT_CONFIG.model, tolerance_tokens=False),
        expected_device_count=2,
        fsdp_devices=1,
        batch_size=96,
        gradient_accumulation_steps=2,
    )
)
_CONFIGS.append(
    dataclasses.replace(
        _PANDA_ALIGNMENT_CONFIG,
        name="pi05_panda_1204_tolerance_flow_alignment_1gpu",
        exp_name="panda_1204_tolerance_flow_alignment_1gpu",
        expected_device_count=1,
        batch_size=18,
    )
)

_LIBERO_ALIGNMENT_REPO = "caozilin/libero_tolerance_flow_alignment_20261209"
_CONFIGS.append(
    dataclasses.replace(
        _PANDA_ALIGNMENT_CONFIG,
        name="pi05_libero_tolerance_flow_alignment_7gpu",
        exp_name="libero_tolerance_flow_alignment_7gpu",
        data=LeRobotLiberoJointDataConfig(
            repo_id=_LIBERO_ALIGNMENT_REPO,
            lerobot_dataset_root=f"data/lerobot/{_LIBERO_ALIGNMENT_REPO}",
            assets=AssetsConfig(assets_dir="data/libero_tolerance_flow_alignment_20261209/normalization"),
            base_config=DataConfig(prompt_from_task=True),
            tolerance_trajectory_action_loss_weight=1.0,
        ),
        expected_device_count=7,
        batch_size=84,
    )
)

# Original pi05 LoRA baseline: one real camera for both training and inference.
_LIBERO_NOMINAL_MAIN_MODEL = dataclasses.replace(
    _LIBERO_TASKMIX20_BASE.model,
    action_horizon=16,
    action_loss_groups=(("action", 0, 7, 1.0),),
    training_image_keys=("base_0_rgb",),
)
_LIBERO_NOMINAL_SINGLEVIEW = dataclasses.replace(
    _LIBERO_TASKMIX20_BASE,
    name="pi05_libero_nominal_singleview_7gpu_bs84",
    exp_name="libero_nominal_singleview_no_ttc_20261212",
    model=_LIBERO_NOMINAL_MAIN_MODEL,
    freeze_filter=_LIBERO_NOMINAL_MAIN_MODEL.get_freeze_filter(),
    data=dataclasses.replace(_LIBERO_TASKMIX20_BASE.data, main_view_only=True),
    fsdp_devices=1,
    expected_device_count=7,
    batch_size=84,
    num_train_steps=15_000,
    lr_schedule=dataclasses.replace(_LIBERO_TASKMIX20_BASE.lr_schedule, decay_steps=15_000),
    save_interval=3_000,
    keep_period=3_000,
)
_CONFIGS.append(_LIBERO_NOMINAL_SINGLEVIEW)
_CONFIGS.append(dataclasses.replace(
    _LIBERO_NOMINAL_SINGLEVIEW,
    name="pi05_libero_beast_singleview_7gpu_bs84",
    exp_name="libero_beast_singleview_h16_k8",
    model=dataclasses.replace(_LIBERO_NOMINAL_MAIN_MODEL, beast=beast.BeastConfig()),
))

_LIBERO_MIX20_SINGLEVIEW_MODEL = dataclasses.replace(
    _LIBERO_NOMINAL_MAIN_MODEL,
    tolerance_tokens=True,
    action_loss_groups=(("action", 0, 7, 1.0), ("rotation_tolerance", 7, 13, 0.5)),
)
_CONFIGS.append(dataclasses.replace(
    _LIBERO_NOMINAL_SINGLEVIEW,
    name="pi05_libero_mix20_balanced_singleview_7gpu_bs84",
    exp_name="libero_mix20_balanced_singleview_no_ttc_20261213",
    model=_LIBERO_MIX20_SINGLEVIEW_MODEL,
    freeze_filter=_LIBERO_MIX20_SINGLEVIEW_MODEL.get_freeze_filter(),
    data=LeRobotLiberoJointDataConfig(
        repo_id="caozilin/libero_reconstructed_taskmix20_balanced_20261213",
        base_config=DataConfig(prompt_from_task=True),
        tolerance_trajectory_action_loss_weight=1.0,
        main_view_only=True,
    ),
    tolerance_balanced_sampling=True,
    tolerance_flow_alignment=False,
))

if len({config.name for config in _CONFIGS}) != len(_CONFIGS):
    raise ValueError("Config names must be unique.")
_CONFIGS_DICT = {config.name: config for config in _CONFIGS}


def cli() -> TrainConfig:
    return tyro.extras.overridable_config_cli({k: (k, v) for k, v in _CONFIGS_DICT.items()})


def get_config(config_name: str) -> TrainConfig:
    """Get a config by name."""
    if config_name not in _CONFIGS_DICT:
        closest = difflib.get_close_matches(config_name, _CONFIGS_DICT.keys(), n=1, cutoff=0.0)
        closest_str = f" Did you mean '{closest[0]}'? " if closest else ""
        raise ValueError(f"Config '{config_name}' not found.{closest_str}")

    return _CONFIGS_DICT[config_name]
