"""Automated validation of canonical robot episodes.

Each check returns (passed, detail). The two FK consistency checks are the strongest: they
recompute the end-effector pose from the logged joint angles with the robot's own kinematic
model and compare it with the logged pose. Wrong angle units, swapped joints, millimetres
read as metres, a pose logged in a different base frame, or quaternions in the wrong order
all break that agreement, even when every column looks plausible on its own.
"""
import numpy as np

from roborosetta.robots import Kinematics, load_model

POS_TOL_M = 0.005        # 5 mm
ROT_TOL_DEG = 2.0
RATE_TOL = 0.10          # 10% from the declared rate
MAX_GAP_PERIODS = 3.5    # tolerates two consecutive dropped frames plus clock jitter
MAX_JOINT_SPEED = 8.0    # rad/s, well above what either arm's actuators deliver here

_KIN = {}


def _kin(robot):
    if robot not in _KIN:
        _KIN[robot] = Kinematics(robot)
    return _KIN[robot]


def quat_angle_deg(a, b):
    dot = np.abs(np.sum(a * b, axis=1)) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return np.degrees(2 * np.arccos(np.clip(dot, -1, 1)))


def check_finite(ep):
    bad = sum(int(~np.isfinite(ep[k]).all()) for k in ("t", "q", "ee_pos", "ee_quat"))
    return bad == 0, f"{bad} fields with NaN/inf"


def check_monotonic(ep):
    dt = np.diff(ep["t"])
    return bool((dt >= 0).all()), f"{int((dt < 0).sum())} backwards steps"


def check_duplicates(ep):
    dt = np.diff(ep["t"])
    return bool((dt != 0).all()), f"{int((dt == 0).sum())} repeated timestamps"


def check_rate(ep):
    dt = np.diff(ep["t"])
    dt = dt[dt > 0]
    if not len(dt):
        return False, "no valid steps"
    measured = 1.0 / np.median(dt)
    return abs(measured / ep["fps"] - 1) <= RATE_TOL, f"measured {measured:.3g} Hz vs declared {ep['fps']:.3g} Hz"


def check_gaps(ep):
    dt = np.diff(ep["t"])
    worst = dt.max() * ep["fps"] if len(dt) else 0
    return worst <= MAX_GAP_PERIODS, f"largest gap {worst:.1f} frame periods"


def check_joint_limits(ep):
    m = load_model(ep["robot"])
    lo, hi = m.jnt_range[:, 0] - 0.05, m.jnt_range[:, 1] + 0.05
    out = ((ep["q"] < lo) | (ep["q"] > hi)).any(axis=1)
    return not out.any(), f"{int(out.sum())} frames outside joint limits"


def check_quat_norm(ep):
    err = np.abs(np.linalg.norm(ep["ee_quat"], axis=1) - 1)
    return bool(err.max() < 1e-3), f"max norm error {err.max():.2e}"


def check_joint_speed(ep):
    dt = np.diff(ep["t"])
    ok = dt > 0
    v = np.abs(np.diff(ep["q"], axis=0)[ok] / dt[ok, None])
    peak = float(v.max()) if v.size else 0.0
    return peak <= MAX_JOINT_SPEED, f"peak joint speed {peak:.1f} rad/s"


def check_fk_position(ep):
    pos, _ = _kin(ep["robot"]).fk_batch(ep["q"])
    err = np.median(np.linalg.norm(pos - ep["ee_pos"], axis=1))
    return err <= POS_TOL_M, f"median FK position error {1000 * err:.1f} mm"


def check_fk_orientation(ep):
    _, quat = _kin(ep["robot"]).fk_batch(ep["q"])
    err = np.median(quat_angle_deg(quat, ep["ee_quat"]))
    return err <= ROT_TOL_DEG, f"median FK orientation error {err:.1f} deg"


CHECKS = {
    "finite": check_finite, "monotonic_time": check_monotonic, "duplicate_time": check_duplicates,
    "sample_rate": check_rate, "frame_gaps": check_gaps, "joint_limits": check_joint_limits,
    "quat_norm": check_quat_norm, "joint_speed": check_joint_speed,
    "fk_position": check_fk_position, "fk_orientation": check_fk_orientation,
}
# NaNs would make the numeric checks below meaningless, so they run only on finite data.
NEEDS_FINITE = set(CHECKS) - {"finite"}


def validate(ep):
    report = {}
    ok, detail = check_finite(ep)
    report["finite"] = {"passed": bool(ok), "detail": detail}
    for name, fn in CHECKS.items():
        if name == "finite":
            continue
        if not ok and name in NEEDS_FINITE:
            report[name] = {"passed": None, "detail": "skipped: non-finite values"}
            continue
        passed, detail = fn(ep)
        report[name] = {"passed": bool(passed), "detail": detail}
    failed = [k for k, v in report.items() if v["passed"] is False]
    return {"passed": not failed, "failed": failed, "checks": report}
