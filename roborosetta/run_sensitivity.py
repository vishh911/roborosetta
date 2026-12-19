"""How small a fault can the validator see? Detection rate vs fault size.

Two subtle, realistic faults that gross checks miss:
- pose_frame_offset: the end-effector pose is logged in a frame shifted by a few millimetres
  (e.g. a mis-measured base mount).
- joint_zero_offset: one joint's encoder zero is off by a fraction of a degree to a few
  degrees (a calibration error); joint values still look perfectly plausible.

    python -m roborosetta.run_sensitivity
"""
import json
import os

import numpy as np

from roborosetta.checks import validate
from roborosetta.robots import ROOT
from roborosetta.simlog import rollout
from roborosetta.sources import SOURCES, harmonise, subsample, to_source

OUT = os.path.join(ROOT, "results")


def episodes(n_per_source, seed0=50_000):
    for s, source in enumerate(SOURCES):
        for i in range(n_per_source):
            seed = seed0 + 1000 * s + i
            rng = np.random.default_rng(seed)
            truth = rollout(SOURCES[source]["robot"], seed)
            jitter, drop = (0.1, 0.02) if source == "lab_b" else (0.0, 0.0)
            frames = subsample(truth, SOURCES[source]["fps"], rng, jitter, drop)
            yield source, frames


def main():
    eps = list(episodes(20))
    results = {"pose_frame_offset_mm": {}, "joint_zero_offset_deg": {}}
    for mm in [1, 2, 3, 5, 7, 10, 20]:
        hits = 0
        for source, fr in eps:
            fr2 = {**fr, "ee_pos": fr["ee_pos"] + np.array([mm / 1000, 0, 0])}
            data, meta = to_source(source, fr2)
            hits += not validate(harmonise(data, meta))["passed"]
        results["pose_frame_offset_mm"][mm] = hits / len(eps)
        print(f"frame offset {mm:>3} mm: detected {100 * hits / len(eps):.0f}%", flush=True)
    for deg in [0.1, 0.25, 0.5, 1.0, 2.0, 5.0]:
        hits = 0
        for source, fr in eps:
            q = fr["q"].copy()
            q[:, 1] += np.radians(deg)  # shoulder joint zero offset
            data, meta = to_source(source, {**fr, "q": q})
            hits += not validate(harmonise(data, meta))["passed"]
        results["joint_zero_offset_deg"][deg] = hits / len(eps)
        print(f"joint zero offset {deg:>4} deg: detected {100 * hits / len(eps):.0f}%", flush=True)
    results["episodes_per_point"] = len(eps)
    with open(os.path.join(OUT, "sensitivity.json"), "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
