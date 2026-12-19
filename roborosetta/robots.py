"""Embodiment registry and MuJoCo helpers.

The registry is the single source of truth for each robot: joint names and limits, units,
end-effector site, control rate and the canonical conventions every dataset is converted
into (SI units, quaternions in w, x, y, z order). It is built from the MJCF model itself, so
it cannot drift from the simulator.
"""
import json
import os
from dataclasses import asdict, dataclass

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, "assets")

ROBOTS = {
    "so101": {"mjcf": "robotstudio_so101/so101.xml", "ee_site": "gripperframe", "arm_joints": 5},
    "panda": {"mjcf": "franka_emika_panda/panda_nohand.xml", "ee_site": "attachment_site", "arm_joints": 7},
}
CANONICAL = {"angle_unit": "rad", "length_unit": "m", "time_unit": "s", "quat_order": "wxyz"}


@dataclass
class Embodiment:
    name: str
    mjcf: str
    ee_site: str
    joint_names: list
    joint_limits: list  # [[lo, hi], ...] in rad
    arm_dof: int
    timestep: float
    conventions: dict

    def to_json(self):
        return asdict(self)


def load_model(name):
    spec = ROBOTS[name]
    return mujoco.MjModel.from_xml_path(os.path.join(ASSETS, spec["mjcf"]))


def build_registry(path=None):
    reg = {}
    for name, spec in ROBOTS.items():
        m = load_model(name)
        joints = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(m.njnt)]
        reg[name] = Embodiment(
            name=name, mjcf=spec["mjcf"], ee_site=spec["ee_site"], joint_names=joints,
            joint_limits=m.jnt_range.tolist(), arm_dof=spec["arm_joints"],
            timestep=float(m.opt.timestep), conventions=dict(CANONICAL),
        ).to_json()
    if path:
        with open(path, "w") as f:
            json.dump(reg, f, indent=2)
    return reg


class Kinematics:
    """Forward kinematics of the end-effector site via MuJoCo, for any joint configuration."""

    def __init__(self, name):
        self.m = load_model(name)
        self.d = mujoco.MjData(self.m)
        self.site = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, ROBOTS[name]["ee_site"])

    def fk(self, q):
        self.d.qpos[: len(q)] = q
        mujoco.mj_kinematics(self.m, self.d)
        pos = self.d.site_xpos[self.site].copy()
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, self.d.site_xmat[self.site])
        return pos, quat  # quat in w, x, y, z

    def fk_batch(self, Q):
        out_p, out_q = np.zeros((len(Q), 3)), np.zeros((len(Q), 4))
        for i, q in enumerate(Q):
            out_p[i], out_q[i] = self.fk(q)
        return out_p, out_q
