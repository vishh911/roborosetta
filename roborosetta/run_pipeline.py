"""End-to-end data pipeline benchmark.

1. Simulate ground-truth episodes for both arms in MuJoCo.
2. Write them as lab_a (SO-101, Parquet) and lab_b (Panda, NPZ) files in native conventions.
3. Inject one fault into a share of the files (11 fault types), leave the rest clean.
4. Ingest every file, harmonise it into the canonical schema and validate it.
5. Score: did each faulty file get flagged, by the check expected to catch it, and did any
   clean file get flagged by mistake?
6. Resample clean episodes to a common 20 Hz grid and measure error against the truth
   (SLERP vs component-wise interpolation for orientation).
7. Release clean episodes as a versioned snapshot with SHA-256 checksums, then re-validate
   the snapshot independently before marking it released.

    python -m roborosetta.run_pipeline
"""
import argparse
import hashlib
import json
import os
import shutil
import tempfile

import numpy as np

from roborosetta.checks import quat_angle_deg, validate
from roborosetta.faults import EXPECTED, FAULTS
from roborosetta.robots import ROOT, build_registry
from roborosetta.simlog import rollout
from roborosetta.sources import SOURCES, harmonise, read_source, resample, save_canonical, source_path, subsample, to_source, write_source

OUT = os.path.join(ROOT, "results")
SCHEMA_VERSION = "1.0.0"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_source_file(source, idx, root, fault, seed):
    rng = np.random.default_rng(seed)
    robot = SOURCES[source]["robot"]
    truth = rollout(robot, seed)
    jitter, drop = (0.1, 0.02) if source == "lab_b" else (0.0, 0.0)
    frames = subsample(truth, SOURCES[source]["fps"], rng, jitter=jitter, drop_prob=drop)
    data, meta = to_source(source, frames)
    if fault:
        data, meta = FAULTS[fault](data, meta, rng)
    path = source_path(root, source, idx)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_source(source, data, meta, path)
    return path, truth


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clean", type=int, default=60, help="clean episodes per source")
    p.add_argument("--per-fault", type=int, default=10, help="faulty episodes per fault type per source")
    args = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    build_registry(os.path.join(OUT, "embodiment_registry.json"))

    work = tempfile.mkdtemp(prefix="roborosetta_")
    plan = []
    for source in SOURCES:
        plan += [(source, None)] * args.clean
        for fault in FAULTS:
            plan += [(source, fault)] * args.per_fault

    rows, clean_eps = [], []
    counters = {s: 0 for s in SOURCES}
    for k, (source, fault) in enumerate(plan):
        idx = counters[source]
        counters[source] += 1
        path, truth = make_source_file(source, idx, work, fault, seed=1000 + k)
        data, meta = read_source(path)
        ep = harmonise(data, meta)
        rep = validate(ep)
        rows.append({"source": source, "robot": meta["robot"], "fault": fault or "clean",
                     "flagged": not rep["passed"], "failed_checks": rep["failed"],
                     "expected_check_fired": bool(fault and set(rep["failed"]) & EXPECTED[fault])})
        if not fault:
            clean_eps.append((source, idx, ep, truth, rep))

    # --- detection scores
    det = {}
    for fault in ["clean", *FAULTS]:
        sub = [r for r in rows if r["fault"] == fault]
        det[fault] = {"n": len(sub), "flagged": sum(r["flagged"] for r in sub),
                      "expected_check_fired": sum(r["expected_check_fired"] for r in sub) if fault != "clean" else None}
    faulty = [r for r in rows if r["fault"] != "clean"]
    clean = [r for r in rows if r["fault"] == "clean"]
    summary = {
        "episodes": len(rows), "faulty": len(faulty), "clean": len(clean),
        "fault_types": len(FAULTS),
        "fault_recall": sum(r["flagged"] for r in faulty) / len(faulty),
        "fault_attribution": sum(r["expected_check_fired"] for r in faulty) / len(faulty),
        "clean_false_positive_rate": sum(r["flagged"] for r in clean) / len(clean),
        "by_fault": det,
    }

    # --- resampling accuracy on clean episodes (20 Hz common grid)
    res = {m: {"rot_deg": [], "joint_rad": []} for m in ("slerp", "nlerp", "linear")}
    for source, idx, ep, truth, _ in clean_eps:
        for method in res:
            r = resample(ep, 20.0, method)
            ti = np.clip(np.searchsorted(truth["t"] - truth["t"][0], r["t"]), 0, len(truth["t"]) - 1)
            res[method]["rot_deg"].append(float(np.mean(quat_angle_deg(r["ee_quat"], truth["ee_quat"][ti]))))
            res[method]["joint_rad"].append(float(np.mean(np.abs(r["q"] - truth["q"][ti]))))
            res[method].setdefault("norm_err", []).append(float(np.max(np.abs(np.linalg.norm(r["ee_quat"], axis=1) - 1))))
    summary["resampling_20hz"] = {m: {k: float(np.mean(v)) for k, v in d.items()} for m, d in res.items()}

    # --- versioned release with an independent snapshot check
    rel = os.path.join(OUT, "release", f"v{SCHEMA_VERSION}")
    if os.path.exists(rel):
        shutil.rmtree(rel)
    os.makedirs(rel)
    manifest = {"schema_version": SCHEMA_VERSION, "conventions": {"angle": "rad", "length": "m", "time": "s", "quat": "wxyz", "rate_hz": 20},
                "registry_sha256": sha256(os.path.join(OUT, "embodiment_registry.json")), "episodes": [],
                "quarantined": [{"source": r["source"], "fault": r["fault"], "failed_checks": r["failed_checks"]} for r in rows if r["flagged"]]}
    for source, idx, ep, _, rep in clean_eps:
        if not rep["passed"]:
            continue
        f = os.path.join(rel, f"{source}_{idx:04d}.npz")
        save_canonical(resample(ep, 20.0, "slerp"), f)
        manifest["episodes"].append({"file": os.path.basename(f), "robot": ep["robot"], "source": source, "sha256": sha256(f)})
    with open(os.path.join(rel, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    snapshot_ok = all(sha256(os.path.join(rel, e["file"])) == e["sha256"] for e in manifest["episodes"])
    for e in manifest["episodes"]:
        z = np.load(os.path.join(rel, e["file"]))
        ep = {"robot": e["robot"], "fps": 20.0, **{k: z[k] for k in ("t", "q", "ee_pos", "ee_quat")}}
        snapshot_ok &= validate(ep)["passed"]
    summary["release"] = {"version": SCHEMA_VERSION, "released_episodes": len(manifest["episodes"]),
                          "quarantined": len(manifest["quarantined"]), "snapshot_check_passed": bool(snapshot_ok)}

    with open(os.path.join(OUT, "pipeline.json"), "w") as fh:
        json.dump({"summary": summary, "rows": rows}, fh, indent=1)
    shutil.rmtree(work)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
