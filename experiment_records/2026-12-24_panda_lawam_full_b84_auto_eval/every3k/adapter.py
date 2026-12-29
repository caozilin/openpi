from tasktol.benchmark.openpi_runner import BenchmarkCase,BenchmarkRunner,MuJoCoVLABenchmarkEnvironment,BenchmarkEnvironmentConfig,_workspace_boundary_mode
from tasktol.benchmark.openpi_parallel import _config_from_dict
def shared(j):
    assert j['config']['tolerance_mode']=='dataset-oracle' and j['frame_mode']=='realtime_nominal'
    return _config_from_dict(dict(j['config'],tolerance_mode='off'))
def run_openpi_episode(j,task,policy,*,seed,instruction,episode_dir,environment_randomization,episode_index):
    config=shared(j)
    environment = MuJoCoVLABenchmarkEnvironment(BenchmarkEnvironmentConfig(
        output_dir=episode_dir,
        robot_uid=config.robot_uid,
        width=task.width,
        height=task.height,
        tolerance_mode=j['config']['tolerance_mode'],
        tolerance_frame_mode=j['frame_mode'],
        oracle_stage_tolerance_bounds_rad=tuple(tuple(v) for v in j['bounds']),
        tolerance_prediction_ema_alpha=config.tolerance_prediction_ema_alpha,
        predicted_tolerance_bounds_only=config.predicted_tolerance_bounds_only,
        action_damping_mode=config.action_damping_mode,
        so3_preprocessor=config.so3_preprocessor,
        dataset_task_id=task.directory.name,
        scene_variant_index=config.scene_variant_index,
        environment_randomization=environment_randomization,
        fixed_training=config.fixed_training,
        orientation_reference_mode=config.orientation_reference_mode,
        placement_difficulty=config.placement_difficulty,
        reachability_map_dir=config.reachability_map_dir,
        workspace_boundary_mode=(
            _workspace_boundary_mode(task, episode_index)
            if config.workspace_boundary else None
        ),
        workspace_boundary_distance_min=(
            config.workspace_boundary_distance_min
        ),
        workspace_boundary_distance_max=(
            config.workspace_boundary_distance_max
        ),
    ))
    try:
        result = BenchmarkRunner(environment).run_case(
            policy,
            BenchmarkCase(
                scene=task.scene,
                task=task.task_id,
                seed=seed,
                instruction=instruction,
                maximum_steps=config.maximum_steps or task.maximum_steps,
                replan_steps=config.replan_steps,
            ),
        )
    finally:
        environment.close()
    return result


