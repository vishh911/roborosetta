# RoboRosetta: robot dataset harmonisation and validation

Robot-learning teams train on data from many robots and labs, and every lab logs it
differently: degrees or radians, millimetres or metres, quaternions as (x, y, z, w) or
(w, x, y, z), timestamps in milliseconds or nanoseconds, different frame rates. Merged
naively, these differences become silent bugs in the training set.

RoboRosetta ingests episodes from two sources with conflicting conventions, harmonises them into
one schema, validates every episode automatically, and publishes only clean data as a
versioned, checksummed release.

## Pipeline

1. **Ground truth.** Episodes are simulated in MuJoCo with two arm models from MuJoCo
   Menagerie: the SO-101 (6 joints) and the Franka Panda (7 joints).
2. **Two sources, two conventions** (`roborosetta/sources.py`):

   | | lab_a | lab_b |
   |---|---|---|
   | Robot | SO-101 | Panda |
   | File | Parquet | NumPy archive |
   | Angles | degrees | radians |
   | Position | metres | millimetres |
   | Quaternion | x, y, z, w | w, x, y, z |
   | Timestamps | ms | ns |
   | Rate | 30 Hz | 15 Hz, clock jitter, occasional dropped frames |

3. **Embodiment registry** (`results/embodiment_registry.json`): joint names, limits,
   end-effector site and canonical conventions per robot, generated from the MJCF so it
   cannot drift from the model.
4. **Harmonisation** into the canonical schema: radians, metres, seconds, wxyz quaternions,
   using each file's declared metadata.
5. **Validation** (`roborosetta/checks.py`), 10 automated checks: finite values, monotonic time,
   duplicate timestamps, sample rate vs declared, frame gaps, joint limits, quaternion
   norm, joint speed, and two **forward-kinematics consistency checks**. These recompute the
   end-effector pose from the logged joint angles with the robot's kinematic model and
   compare it with the logged pose, which exposes unit, frame and ordering errors even when
   each column looks plausible on its own.
6. **Resampling** to a common 20 Hz grid: linear for joints and position, SLERP for
   orientation.
7. **Release** (`results/release/v1.0.0/manifest.json`): clean episodes with SHA-256
   checksums, quarantined episodes with the checks they failed, and an independent snapshot
   check that re-hashes and re-validates every released file before release.

## Results

### Fault detection (340 episodes: 120 clean, 220 with one injected fault)

| Fault (20 episodes each) | Caught | Caught by the expected check |
|---|---|---|
| Angles in degrees, metadata says radians | 20/20 | 20/20 |
| Quaternion order mislabelled | 20/20 | 20/20 |
| Length unit mislabelled (mm vs m) | 20/20 | 20/20 |
| Pose logged in a frame shifted by 10 cm | 20/20 | 20/20 |
| Time unit mislabelled | 20/20 | 20/20 |
| Block of frames dropped | 20/20 | 20/20 |
| Timestamps out of order | 20/20 | 20/20 |
| NaN values | 20/20 | 20/20 |
| Single-frame joint glitch | 20/20 | 20/20 |
| Two joint columns swapped | 20/20 | 20/20 |
| Duplicated frames | 20/20 | 20/20 |
| **Clean episodes wrongly flagged** | **1/120 (0.8%)** | one fast SO-101 motion tripped the joint-speed limit |

The released snapshot holds the 119 clean episodes that passed, and 221 episodes went to
quarantine with their failure reasons.

### Detection limits (40 episodes per point)

The gross faults above are easy. These two are not: the values stay plausible and only the
kinematic consistency checks can see them.

| Base-frame offset | 1 mm | 2 mm | 3 mm | 5 mm | 7 mm | 10 mm |
|---|---|---|---|---|---|---|
| Detected | 0% | 0% | 0% | 80% | 100% | 100% |

| Joint encoder zero offset | 0.1° | 0.25° | 0.5° | 1° | 2° | 5° |
|---|---|---|---|---|---|---|
| Detected | 0% | 0% | 22% | 90% | 100% | 100% |

The validator reliably flags calibration errors of about 1 degree on a single joint, and
pose-frame errors of 7 mm or more. Both limits follow from the 5 mm / 2 degree tolerances in
`checks.py`, which were set to keep false alarms on clean data near zero.

### Resampling to 20 Hz (clean episodes)

Mean orientation error against the simulator truth is 0.45 degrees for SLERP and for
renormalised linear interpolation. Plain component-wise interpolation matches that angle
but produces non-unit quaternions (norm error up to 0.005), which downstream code that
assumes unit quaternions would silently mishandle. At these frame rates the per-step
rotations are small, so SLERP's advantage is correctness rather than accuracy.

## Limitations

The data is simulated, so there are no real sensor artefacts beyond the ones injected here
(clock jitter, dropped frames, the 11 fault types). Detection thresholds were set on this
data and would need re-tuning on a real robot's noise.

## Run

```bash
pip install -r requirements.txt
./fetch_models.sh                       # arm models from MuJoCo Menagerie
python -m roborosetta.run_pipeline           # about 35 seconds on CPU
python -m roborosetta.run_sensitivity        # about 20 seconds
python -m unittest discover tests
```
