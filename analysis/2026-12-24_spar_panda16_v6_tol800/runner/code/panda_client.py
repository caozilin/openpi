"""Use with the Panda-specific SPAR server and a reset MuJoCoVLABenchmarkEnvironment."""

import base64
from panda_state import observation_state

import numpy as np
from waypoint import VERSION
from waypoint import execute_waypoint


def make_observation(obs):
    images = []
    for key in ("observation/image", "observation/wrist_image"):
        image = obs[key]
        if image.shape != (384, 512, 3) or image.dtype != np.uint8 or not np.any(image):
            raise ValueError("Panda requires rendered 512x384 dual RGB frames")
        images.append(base64.b64encode(image.tobytes()).decode("ascii"))
    return images


def run_episode(env, obs, post, *, episode_id, max_turns, max_ticks, use_tolerance):
    """post(endpoint, payload) sends JSON to serve_async. Return per-turn evidence."""
    from episode_format import PROMPT_SCHEMA_VERSION
    from episode_format import parse_tasktol_action_json

    if PROMPT_SCHEMA_VERSION != VERSION:
        raise ValueError("Wrong training/serving format")
    if getattr(env, "config", None) is not None and not env.config.single_semantic_subtask:
        raise ValueError("Panda16 needs BenchmarkEnvironmentConfig(single_semantic_subtask=True)")
    trace = []
    used = 0
    renderer = None
    try:
        for idx in range(max_turns):
            if used >= max_ticks:
                break
            # Media-free environments supply black placeholders. Render at the
            # decision boundary with the same camera routine as record_media.
            if getattr(getattr(env, "config", None), "record_media", True) is False:
                import mujoco
                from tasktol.benchmark.environment import _render

                if renderer is None:
                    env.model.vis.global_.offwidth = max(env.model.vis.global_.offwidth, 512)
                    env.model.vis.global_.offheight = max(env.model.vis.global_.offheight, 384)
                    renderer = mujoco.Renderer(env.model, height=384, width=512)
                obs = {
                    "prompt": obs["prompt"],
                    "observation/image": _render(renderer, env.data, "front_view").copy(),
                    "observation/wrist_image": _render(renderer, env.data, "wrist_camera").copy(),
                }
            images = make_observation(obs)
            req = {
                "episode_id": episode_id,
                "turn_index": idx,
                "images": images,
                "state": observation_state(env),
                "mirror_instruction": False,
            }
            if idx:
                req["prev_assistant_text"] = trace[-1]["response"]["text"]
            else:
                req["task"] = obs["prompt"]
            response = post("/action", req)
            if response["prompt_schema"] != VERSION:
                raise ValueError("Server does not use nominal-delta prompts")
            action = parse_tasktol_action_json(response["text"])
            trace.append(
                {
                    "start": used,
                    "response": response,
                    "nominal_position": env.target.position.tolist(),
                    "nominal_rotation": env.target.rotation.tolist(),
                }
            )
            obs, done, n = execute_waypoint(env, action, budget=max_ticks - used, use_tolerance=use_tolerance)
            used += n
            trace[-1]["end"] = used
            if done:
                return trace
        env.mark_timeout()
        return trace
    finally:
        if renderer is not None:
            renderer.close()
        post("/close", {"episode_id": episode_id})
