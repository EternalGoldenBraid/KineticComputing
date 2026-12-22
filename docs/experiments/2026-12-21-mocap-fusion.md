---
parent: experiments/index
nav: "Mocap fusion"
owner: local-agent
date: 2026-12-21
status: done
verdict:
  result: supported
  claim: "In this simulated setting on one recording, IMU accelerations plus bone-length constraints reduce held-out error versus raw camera; the time-shifted control removes the IMU gain."
  confidence: hypothesis
nodata: observations are simulated; the reference is a single public mocap recording kept outside the repository
topic: multimodal
question: "On one recorded motion sequence with simulated camera and IMU observations, does a factor-graph MAP estimate with spatial constraints beat raw observations and simple smoothing on held-out reference positions?"
card:
  gist: "Fuse simulated camera and IMU observations of one recorded motion with a factor-graph MAP estimate; compare to raw and smoothed observations."
  tests:
    - {id: beats-raw, name: "Model error below raw camera on a held-out segment", state: done, doer: local-agent, rank: 1}
    - {id: imu-control, name: "Time-shifted IMU removes the IMU benefit", state: done, doer: local-agent, rank: 2}
---

# Mocap fusion: spatial and temporal inference on one recorded motion

2026-12-21. **Done: the pipeline runs end to end; results are exploratory and come from one recording with simulated sensors.** Back to [Experiments](/experiments/). Context: issue #1, [WP5](/research/multimodal-kinematic-inference) fallback path.

## Result in one line

On a held-out 6.7 s segment, adding simulated IMU accelerations and bone-length constraints to a camera-only model cut the mean joint error from 0.37 to 0.23 bone lengths, and from 0.94 to 0.59 during occlusions. A time-shifted IMU control made it worse (0.44).

## What was done

- **Reference motion:** CMU mocap subject 02, trial 05 (walking with arm swing), 16 joints, downsampled 120 Hz to 30 Hz.
- **Simulated observations** (not real sensors): camera-like noisy 3-D joint positions at 10 Hz with 20 % random dropout and two 1.2 s occlusions (arms, then legs); IMU-like noisy accelerations at 7 sites, every frame.
- **Model** (`model.py`): Gaussian factors on joint positions: smooth-motion prior (white acceleration), camera position, IMU acceleration, and bone-length constraint (nonlinear, skeleton assumed known).
- **Inference** (`inference.py`): MAP estimate by Levenberg-Marquardt with sparse direct solves. The model contains no solver code.
- **Comparisons:** raw camera (linearly interpolated), Savitzky-Golay smoothing, four model variants (with and without IMU and bones), and a control with the IMU stream shifted 0.5 s.
- **Protocol:** the smoothness weight was chosen on frames 0–199 (a 3-value grid, noise seed 100). Everything else was fixed. Metrics come from the disjoint segment frames 232–431, over 5 noise seeds (1000–1004). The seeds vary only the sensor noise; the motion is the same.

## Results

Error is RMSE against the reference in units of mean bone length (u = 4.39 BVH units). "Occluded" uses only joint-frames hidden from the camera.

| Method | All frames | Occluded | Bone-length violation |
| --- | --- | --- | --- |
| raw camera (interpolated) | 0.370 ± 0.013 | 0.937 ± 0.038 | 0.110 |
| Savitzky-Golay baseline | 0.366 ± 0.014 | 0.936 ± 0.038 | 0.104 |
| model: camera | 0.364 ± 0.029 | 0.945 ± 0.082 | 0.103 |
| model: camera + bones | 0.339 ± 0.020 | 0.897 ± 0.058 | 0.001 |
| model: camera + IMU | 0.311 ± 0.033 | 0.791 ± 0.094 | 0.115 |
| **model: camera + IMU + bones** | **0.233 ± 0.021** | **0.590 ± 0.062** | 0.003 |
| control: shifted IMU + camera + bones | 0.437 ± 0.016 | 1.153 ± 0.042 | 0.002 |

All observations are **simulated** from a recorded CMU motion; results are a **hypothesis** (one recording, one subject). Time is seconds since the start of the held-out segment (frame 232 of the recording, 30 Hz).

**Explorer.** Skeletons (reference, raw camera, best model), mean joint error (mean ±1 SD over n=5 noise seeds) and the right-hand coordinate share one time cursor: press Play, drag the slider, or hover. The skeletons and the hand curves show noise seed 1000 only (n=1). Shaded bands mark the occlusions.

<iframe src="/exp/mocap-fusion/explorer.html" style="width:100%;height:1000px;border:0;background:#111418" title="Mocap fusion explorer"></iframe>

*Source: `data/cmu/02_05.bvh` (not committed) · script `src/kineticcomputing/experiments/mocap_plots.py` · regenerate: `uv run python -m kineticcomputing.experiments.mocap_fusion --seeds 5`.*

**RMSE by method.** Mean ±1 SD over n=5 noise seeds; same colour per condition as above.

<iframe src="/exp/mocap-fusion/rmse.html" style="width:100%;height:580px;border:0;background:#111418" title="RMSE by method"></iframe>

*Same source, script and command as above; numbers also in `docs/public/exp/mocap-fusion/metrics.json`.*

## Reading the results

- A camera-only model is no better than interpolation. The smoothness prior alone cannot recover motion that happens inside a gap.
- The IMU stream carries the information that a gap removes. The shifted-IMU control gets worse than camera-only, so the gain comes from the timing alignment, not from extra constraints.
- Bone constraints reduce length violations by about 40–100x and add a smaller accuracy gain; the two together give the largest gain.
- Reconstruction inside the arm gap is still too small (the trajectory plot shows the hand peak undershot). The IMU noise is weak against the prior there.

## What we learned

- The factor-graph form (model separate from solver) was enough for this fusion problem: four factor types, one generic solver, no tracker.
- Where observations are missing, an extra modality whose timing is aligned does the work; priors and smoothing alone do not.
- This is a hypothesis-level result: simulated, idealized IMU, one recording, one subject.

## Limitations

- **One recording, one subject.** The noise seeds do not give a generalization estimate.
- **Simulated sensors, idealized.** IMU accelerations are in the global frame, with no gravity, bias, drift or sensor-to-segment misalignment. Real IMUs would be harder. The noise levels (camera 0.1 u, IMU 0.02 u/dt²) were chosen by me and the gain depends on them; no sensitivity sweep was run.
- **Known skeleton.** Bone lengths come from the reference itself.
- **Coarse tuning.** One smoothness parameter on a 3-point grid; the control variant chose the grid edge.
- **No real eurythmy data.** See below.

## Failures and changes during the work

- First solver (`scipy.optimize.least_squares` with LSMR) was too slow and inexact. Replaced with a sparse direct Levenberg-Marquardt; a test checks it against a dense solution.
- The IMU noise was first set so its signal-to-noise ratio was about 1. After a profiling run of single solves, I lowered it to 0.02 u/dt² before the reported run. That choice was made after seeing a profiling result, so treat the IMU gain as conditional on it. The reported run is the only complete experiment run.

## Eurythmy: not met

The bounded search found no clearly licensed speech-eurythmy clip with usable speech and full-body view. Candidates were an Internet Archive copy of a French round-table talk with unclear rights, and two unrelated computer-animation films with the word in the title. Wikimedia Commons search was unavailable (server busy). The eurythmy objective of [WP6](/research/eurythmy-exploration) is therefore unmet; no audio features, pose extraction or cross-modal baseline were attempted.

## Provenance and permissions

| Item | Source | Terms |
| --- | --- | --- |
| `02_05.bvh` | CMU Graphics Lab Motion Capture Database, BVH conversion by B. Hahne; fetched from `una-dinosauria/cmu-mocap`, path `data/002/02_05.bvh` | The accompanying READMEFIRST (as described by the mirror's README) says the data may be used freely. I could not check the CMU site itself because it was unreachable during the work, and I did not read READMEFIRST's legal text in full. |

The BVH is not committed (`data/` is gitignored). The plots and `metrics.json` here are derived results, not motion data. Cite the CMU database and B. Hahne's conversion when reusing.

## Reproduce

```bash
mkdir -p data/cmu && curl -o data/cmu/02_05.bvh \
  https://raw.githubusercontent.com/una-dinosauria/cmu-mocap/master/data/002/02_05.bvh
uv sync
uv run pytest
uv run python -m kineticcomputing.experiments.mocap_fusion --seeds 5
```

Python 3.12.14, seeds above. Runtime 185 s total on this machine (about 4.5 s per solve with bones). Outputs: `docs/public/exp/mocap-fusion/` (`metrics.json` has all numbers and the chosen weights).

## Next

- Sensitivity of the gain to sensor noise, and a gravity, bias and sensor-frame IMU model.
- Replace the idealised IMU with real data once TotalCapture access exists.
- Tie the position-only state to joint angles (kinematic graph) instead of free joint positions.
