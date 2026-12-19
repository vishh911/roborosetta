"""Two robot-data sources with conflicting conventions, and the adapters that harmonise them.

lab_a (SO-101 arm): Parquet table, joint angles in degrees, quaternions in x, y, z, w order,
                    timestamps in milliseconds, recorded at 30 Hz.
lab_b (Panda arm):  NumPy archive, joint angles in radians, end-effector position in
                    millimetres, quaternions in w, x, y, z order, timestamps in nanoseconds,
                    nominally 15 Hz with clock jitter and occasional single dropped frames.

Every file ships with a metadata JSON that declares its conventions. The adapters trust that
metadata to convert into the canonical episode (SI units, wxyz quaternions, seconds); the
validator is what catches files whose metadata is wrong.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation, Slerp

from roborosetta.robots import ROBOTS

SOURCES = {
    "lab_a": {"robot": "so101", "fps": 30.0, "angle_unit": "deg", "length_unit": "m",
              "quat_order": "xyzw", "time_unit": "ms", "format": "parquet"},
    "lab_b": {"robot": "panda", "fps": 15.0, "angle_unit": "rad", "length_unit": "mm",
              "quat_order": "wxyz", "time_unit": "ns", "format": "npz"},
}
TIME_SCALE = {"s": 1.0, "ms": 1e-3, "ns": 1e-9}
LENGTH_SCALE = {"m": 1.0, "mm": 1e-3}


def subsample(truth, fps, rng, jitter=0.0, drop_prob=0.0):
    """Picks frames from the simulator-rate truth at a target rate, with optional clock jitter."""
    t = truth["t"]
    grid = np.arange(t[0], t[-1], 1.0 / fps)
    if jitter:
        grid = grid + rng.uniform(-jitter, jitter, len(grid)) / fps
    idx = np.unique(np.clip(np.searchsorted(t, grid), 0, len(t) - 1))
    if drop_prob:
        keep = rng.random(len(idx)) >= drop_prob
        keep[0] = keep[-1] = True
        idx = idx[keep]
    return {k: v[idx] for k, v in truth.items() if k != "ctrl"}


def to_source(source, frames):
    """Renders canonical frames in the source's native conventions. Returns (data, metadata)."""
    meta = dict(SOURCES[source])
    q = frames["q"] if meta["angle_unit"] == "rad" else np.degrees(frames["q"])
    pos = frames["ee_pos"] / LENGTH_SCALE[meta["length_unit"]]
    quat = frames["ee_quat"] if meta["quat_order"] == "wxyz" else frames["ee_quat"][:, [1, 2, 3, 0]]
    t = frames["t"] / TIME_SCALE[meta["time_unit"]]
    if meta["time_unit"] != "s":
        t = np.round(t).astype(np.int64)
    return {"t": t, "q": q, "ee_pos": pos, "ee_quat": quat}, meta


def write_source(source, data, meta, path):
    joints = ROBOTS[SOURCES[source]["robot"]]
    if meta["format"] == "parquet":
        cols = {"timestamp": data["t"]}
        for j in range(data["q"].shape[1]):
            cols[f"joint_{j}"] = data["q"][:, j]
        for i, a in enumerate("xyz"):
            cols[f"ee_{a}"] = data["ee_pos"][:, i]
        for i, a in enumerate(meta["quat_order"]):
            cols[f"quat_{i}"] = data["ee_quat"][:, i]
        pd.DataFrame(cols).to_parquet(path + ".parquet", index=False)
    else:
        np.savez(path + ".npz", **data)
    with open(path + ".meta.json", "w") as f:
        json.dump(meta, f)
    return joints


def read_source(path):
    with open(path + ".meta.json") as f:
        meta = json.load(f)
    if meta["format"] == "parquet":
        df = pd.read_parquet(path + ".parquet")
        qcols = sorted([c for c in df.columns if c.startswith("joint_")], key=lambda c: int(c.split("_")[1]))
        data = {"t": df["timestamp"].to_numpy(), "q": df[qcols].to_numpy(),
                "ee_pos": df[["ee_x", "ee_y", "ee_z"]].to_numpy(),
                "ee_quat": df[[f"quat_{i}" for i in range(4)]].to_numpy()}
    else:
        z = np.load(path + ".npz")
        data = {k: z[k] for k in ("t", "q", "ee_pos", "ee_quat")}
    return data, meta


def harmonise(data, meta):
    """Converts a source episode into the canonical schema using its declared metadata."""
    t = data["t"].astype(np.float64) * TIME_SCALE[meta["time_unit"]]
    q = data["q"].astype(np.float64)
    if meta["angle_unit"] == "deg":
        q = np.radians(q)
    pos = data["ee_pos"].astype(np.float64) * LENGTH_SCALE[meta["length_unit"]]
    quat = data["ee_quat"].astype(np.float64)
    if meta["quat_order"] == "xyzw":
        quat = quat[:, [3, 0, 1, 2]]
    return {"robot": meta["robot"], "t": t - t[0] if len(t) else t, "q": q, "ee_pos": pos,
            "ee_quat": quat, "fps": meta["fps"]}


def resample(ep, fps, method="slerp"):
    """Resamples a canonical episode onto a uniform grid: linear joints/position, SLERP rotations."""
    t = ep["t"]
    grid = np.arange(t[0], t[-1], 1.0 / fps)
    q = np.stack([np.interp(grid, t, ep["q"][:, j]) for j in range(ep["q"].shape[1])], axis=1)
    pos = np.stack([np.interp(grid, t, ep["ee_pos"][:, j]) for j in range(3)], axis=1)
    quat_xyzw = ep["ee_quat"][:, [1, 2, 3, 0]]
    if method == "slerp":
        r = Slerp(t, Rotation.from_quat(quat_xyzw))(grid).as_quat()
    else:  # component-wise linear interpolation, renormalised (NLERP), with sign alignment
        qx = quat_xyzw.copy()
        for i in range(1, len(qx)):
            if np.dot(qx[i], qx[i - 1]) < 0:
                qx[i] = -qx[i]
        r = np.stack([np.interp(grid, t, qx[:, j]) for j in range(4)], axis=1)
        if method == "nlerp":
            r /= np.linalg.norm(r, axis=1, keepdims=True)
    return {**ep, "t": grid, "q": q, "ee_pos": pos, "ee_quat": r[:, [3, 0, 1, 2]], "fps": fps}


def save_canonical(ep, path):
    np.savez_compressed(path, t=ep["t"], q=ep["q"], ee_pos=ep["ee_pos"], ee_quat=ep["ee_quat"])


def source_path(root, source, idx):
    return os.path.join(root, source, f"episode_{idx:04d}")
