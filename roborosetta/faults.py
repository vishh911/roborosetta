"""Realistic data faults, injected into source files before ingestion.

Each fault mimics a bug seen when merging robot datasets from different teams: wrong units
in the metadata, a different quaternion order, a pose logged in another frame, clock and
logging glitches. EXPECTED lists the check(s) that should catch each one.
"""
import numpy as np

FAULTS = {
    "angles_deg_labelled_rad": lambda d, m, r: (d, {**m, "angle_unit": "rad"}) if m["angle_unit"] == "deg" else ({**d, "q": np.degrees(d["q"])}, m),
    "quat_order_mislabelled": lambda d, m, r: (d, {**m, "quat_order": "wxyz" if m["quat_order"] == "xyzw" else "xyzw"}),
    "length_unit_mislabelled": lambda d, m, r: (d, {**m, "length_unit": "m" if m["length_unit"] == "mm" else "mm"}),
    "pose_in_other_frame": lambda d, m, r: ({**d, "ee_pos": d["ee_pos"] + _offset(m)}, m),
    "time_unit_mislabelled": lambda d, m, r: (d, {**m, "time_unit": {"ms": "s", "ns": "ms", "s": "ms"}[m["time_unit"]]}),
    "dropped_block": lambda d, m, r: (_drop_block(d, r), m),
    "out_of_order_time": lambda d, m, r: (_swap_times(d, r), m),
    "nan_values": lambda d, m, r: (_nan(d, r), m),
    "joint_glitch": lambda d, m, r: (_glitch(d, m, r), m),
    "joint_columns_swapped": lambda d, m, r: (_swap_joints(d), m),
    "duplicate_frames": lambda d, m, r: (_duplicate(d, r), m),
}

EXPECTED = {
    "angles_deg_labelled_rad": {"joint_limits", "fk_position", "joint_speed"},
    "quat_order_mislabelled": {"fk_orientation"},
    "length_unit_mislabelled": {"fk_position"},
    "pose_in_other_frame": {"fk_position"},
    "time_unit_mislabelled": {"sample_rate"},
    "dropped_block": {"frame_gaps"},
    "out_of_order_time": {"monotonic_time"},
    "nan_values": {"finite"},
    "joint_glitch": {"joint_speed"},
    "joint_columns_swapped": {"fk_position", "fk_orientation", "joint_limits"},
    "duplicate_frames": {"duplicate_time"},
}


def _offset(meta):
    off = np.array([0.10, 0.0, 0.0])  # base frame shifted by 10 cm
    return off / (1e-3 if meta["length_unit"] == "mm" else 1.0)


def _drop_block(d, rng):
    n = len(d["t"])
    start = rng.integers(n // 4, n // 2)
    keep = np.ones(n, bool)
    keep[start:start + max(6, n // 10)] = False
    return {k: v[keep] for k, v in d.items()}


def _swap_times(d, rng):
    t = d["t"].copy()
    i = rng.integers(5, len(t) - 6)
    t[i], t[i + 1] = t[i + 1], t[i]
    return {**d, "t": t}


def _nan(d, rng):
    q = d["q"].astype(float).copy()
    q[rng.integers(len(q)), rng.integers(q.shape[1])] = np.nan
    return {**d, "q": q}


def _glitch(d, meta, rng):
    q = d["q"].astype(float).copy()
    i = rng.integers(5, len(q) - 5)
    q[i, 1] += 1.2 if meta["angle_unit"] == "rad" else np.degrees(1.2)
    return {**d, "q": q}


def _swap_joints(d):
    q = d["q"].copy()
    q[:, [1, 2]] = q[:, [2, 1]]
    return {**d, "q": q}


def _duplicate(d, rng):
    i = rng.integers(5, len(d["t"]) - 5)
    idx = np.insert(np.arange(len(d["t"])), i, i)
    return {k: v[idx] for k, v in d.items()}
