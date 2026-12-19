"""Generates ground-truth robot episodes in MuJoCo.

Each episode drives the arm through smooth random joint targets with the model's own
position actuators and records time, joint positions, end-effector position and orientation
at the simulator rate. These are the "truth" that the two source formats are derived from,
so every conversion and every check can be scored exactly.
"""
import mujoco
import numpy as np

from roborosetta.robots import ROBOTS, load_model


def smooth_targets(rng, lo, hi, n_steps, n_knots=6):
    """Cubic-smoothstep interpolation between random joint waypoints inside the limits."""
    knots = rng.uniform(lo + 0.15 * (hi - lo), hi - 0.15 * (hi - lo), size=(n_knots, len(lo)))
    s = np.linspace(0, n_knots - 1, n_steps)
    i = np.minimum(s.astype(int), n_knots - 2)
    u = s - i
    u = u * u * (3 - 2 * u)
    return knots[i] * (1 - u[:, None]) + knots[i + 1] * u[:, None]


def rollout(name, seed, seconds=6.0, model=None, targets=None):
    """Returns dict with t (s), q (rad), ee_pos (m), ee_quat (wxyz) at the simulator rate."""
    m = model if model is not None else load_model(name)
    d = mujoco.MjData(m)
    rng = np.random.default_rng(seed)
    n = int(seconds / m.opt.timestep)
    lo, hi = m.jnt_range[:, 0], m.jnt_range[:, 1]
    if targets is None:
        targets = smooth_targets(rng, lo, hi, n)
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, ROBOTS[name]["ee_site"])
    d.qpos[:] = targets[0]
    mujoco.mj_forward(m, d)
    T, Q, P, R = [], [], [], []
    quat = np.zeros(4)
    for k in range(n):
        d.ctrl[: m.nu] = targets[k, : m.nu]
        mujoco.mj_step(m, d)
        mujoco.mju_mat2Quat(quat, d.site_xmat[site])
        T.append(d.time)
        Q.append(d.qpos[: m.nq].copy())
        P.append(d.site_xpos[site].copy())
        R.append(quat.copy())
    return {"t": np.array(T), "q": np.array(Q), "ee_pos": np.array(P), "ee_quat": np.array(R),
            "ctrl": targets}
