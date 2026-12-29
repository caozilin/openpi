"""Causal per-turn Panda state, shared by expert replay and live client."""
import numpy as np
from scipy.spatial.transform import Rotation

def _round(x, n):
    return [round(float(v),n) or 0 for v in x]

def observation_state(env):
    obs=env._cached_raw
    ref=env.target
    rotation=np.asarray(ref.rotation)
    error=Rotation.from_matrix(obs["rotation"] @ rotation.T).as_rotvec()
    measured=np.asarray(obs["position"])
    return dict(ee_cm=_round(100*measured,2),
                width_cm=round(100*float(np.sum(obs["fingers"])),2) or 0,
                closed_cmd=int(env.gripper_closed),
                nominal_cm=_round(100*np.asarray(ref.position),2),
                nominal_R6=_round(rotation[:,:2].T.flatten(),4),
                ee_minus_nominal_rotvec_rad=_round(error,4))
