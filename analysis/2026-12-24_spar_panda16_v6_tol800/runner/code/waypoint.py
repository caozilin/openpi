"""Panda SPAR: measured state is an observation only. Deltas refer to nominal waypoints."""

import math

import numpy as np
from scipy.spatial.transform import Rotation
from spar.data_engine.robodesk import POSE_QUANTITIES
from spar.data_engine.robodesk import compact_rpy_delta
from spar.data_engine.robodesk import matrix_to_rpy
from spar.data_engine.robodesk import rpy_to_matrix

VERSION = "panda16_spar_nominal_delta_v6_cubic_tol"


def encode_arm(p0, r0, p1, r1):
    """World metres -> base cm increments (fixed Panda base rotation is identity)."""
    xyz = [round(float(x), 2) for x in (p1 - p0) * 100]
    rpy = [round(float(x), 3) for x in compact_rpy_delta(matrix_to_rpy(r0), matrix_to_rpy(r1))]
    return dict(zip(POSE_QUANTITIES, xyz + rpy, strict=True))


def decode_arm(p0, r0, arm):
    if set(arm) != set(POSE_QUANTITIES):
        raise ValueError("Expected exactly six arm fields")
    delta = np.array([arm[k] for k in POSE_QUANTITIES], dtype=float)
    if delta.shape != (6,) or not np.isfinite(delta).all():
        raise ValueError("Invalid nominal arm delta")
    # An exact hold must stay a hold even near the Euler singularity.
    r1 = rpy_to_matrix(matrix_to_rpy(r0) + delta[3:]) if delta[3:].any() else r0.copy()
    return p0 + delta[:3] / 100, r1



def arrived(env,previous_width,use_tolerance):
    import mujoco
    raw=env._cached_raw
    width=float(sum(raw["fingers"]))
    jac=np.empty((6,env.model.nv))
    mujoco.mj_jacSite(env.model,env.data,jac[:3],jac[3:],env.handles.ee_site_id)
    vel=jac@env.data.qvel
    v,w=np.linalg.norm(vel[:3]),np.linalg.norm(vel[3:])
    goal=env._instantaneous_rotation_target if use_tolerance else env.target.rotation
    dp=np.linalg.norm(raw["position"]-env.target.position)
    dr=Rotation.from_matrix(raw["rotation"]@goal.T).magnitude()
    stable=abs(width-previous_width)<.0005 and (env.gripper_closed or width>.075)
    return dict(dp_mm=1000*float(dp),dr_rad=float(dr),v_mm_s=1000*float(v),omega=float(w),
                grip=bool(stable),ready=bool(stable and dp<.003 and dr<.02 and v<.03 and w<.15))

cap_p=.015
cap_r=np.pi/40
def schedule(dist,ang,grip):
    n=max(grip,math.ceil(dist/cap_p),math.ceil(ang/cap_r))
    if dist+ang<1.e-12:return np.ones(n)/n
    n=max(n,3)
    while True:
        u=np.arange(n+1,dtype=float)/n
        coef=np.diff(u*u*(3-2*u))
        if coef.max()*dist<=cap_p+1e-12 and coef.max()*ang<=cap_r+1e-12:
            assert coef.min()>0 and abs(coef.sum()-1)<1e-12
            return coef
        n+=1
def execute_waypoint(env,prediction,*,budget,use_tolerance):
    from tasktol.policies.base import PolicyStep
    from bounds import values
    limits=np.array(values(prediction)) if use_tolerance else None
    if budget<1:raise ValueError('Empty control budget')
    p0,r0=env.target.position.copy(),env.target.rotation.copy()
    p1,r1=decode_arm(p0,r0,prediction['arm'])
    dp=p1-p0;dr=Rotation.from_matrix(r1@r0.T).as_rotvec()
    width=prediction['gripper']['width']
    if not math.isfinite(width):raise ValueError('Invalid gripper command')
    closed=env.gripper_closed if width==0 else width<0
    inc=schedule(np.linalg.norm(dp),np.linalg.norm(dr),10 if closed!=env.gripper_closed else 1)
    steps=len(inc);s=0.
    for tick in range(1,min(budget,steps+10)+1):
        previous=float(sum(env._cached_raw['fingers']))
        frac=inc[tick-1] if tick<=steps else 0.
        s+=frac
        action=np.r_[dp*frac,dr*frac,1. if closed else -1.]
        obs,done=env.step(PolicyStep(action,rotation_tolerance_rad=limits))
        info=dict(tick=tick,move=steps,extra=max(0,tick-steps),terminal=bool(done))
        env._frames[-1]['waypoint_end']=info
        assert np.linalg.norm(env.target.position-p0-s*dp)<1e-8
        assert np.linalg.norm(env.target.rotation-Rotation.from_rotvec(s*dr).as_matrix()@r0)<1.e-7
        if done:return obs,True,tick
        if tick>=steps:
            info.update(arrived(env,previous,use_tolerance))
            if info['ready']:return obs,False,tick
    env.mark_timeout()
    env._override_reason='waypoint_timeout' if tick>=steps+10 else 'timeout'
    return obs,True,tick
