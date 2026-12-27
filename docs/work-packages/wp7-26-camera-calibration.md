---
parent: research/kinetic-interface
nav: "7.26 Multi-camera calibration"
status: proposed
owner: Plumb (calibration owner); Cairn (geometry), Vernier (view, checks), Moss (app); Helm (WP7 lead)
date: 2026-12-27
---

# WP7.26: Multi-camera calibration and 3D fusion

**Goal.** Calibrate N webcams from a moving hand, then fuse their landmarks in 3D, with the uncertainty and the evidence of accuracy visible on screen. Replaces the 2D image-plane map, which gives no depth.

Module inventory, build log and synthetic findings: [WP7.25](/work-packages/wp7-25-calibration-debug). **Everything is synthetic only; nothing has run on real cameras.**

## Decisions (proposals until Nicklas accepts)

1. Calibrate, then fuse. Landmarks come from per-camera 2D pose; calibrated cameras triangulate them. No image stitching.
2. Geometry is up to scale (reference baseline = 1). A known baseline or bone length is an optional prior.
3. The moving hand is the calibration target. Bone lengths are unknown constants shared across all frames in the bundle adjustment. No checkerboard.
4. The same node in two cameras need not be the same 3D point. The uncertainty is shown.
5. Entered baseline and direction are ground truth to compare against.

## Method

| Step | What | Code |
|---|---|---|
| Clock | Clap sync gives each camera an offset and picture lag. Frames are paired within 40 ms on the reference clock. | `audio_sync.py`, `calibsync.py` |
| Intrinsics | Focal from the spec field-of-view table, optionally refined in the adjustment; flagged weak if poorly constrained. V4L2 gives no focal length. | `intrinsics.py` |
| Extrinsics | Essential matrix with RANSAC and cheirality give the initial pose per camera against the reference; triangulate; then a sparse bundle adjustment over poses, 3D points, shared bone lengths and optional focal. Residual: reprojection error in pixels. | `camgeom.py`, `calibrate_online.py` |
| Verdict | `agree` only when n ≥ 25 frames, points non-planar, parallax ≥ 2°, rotation sd ≤ 2°. Otherwise `calibrating` with reasons. | `calibrate_online.py` |
| Fusion | `Fuser3D`: iterated EKF in the reference frame, a projection factor per camera, a wide initial prior that shrinks with observations. | `fuse3d.py` |
| Persistence | `data/calibration/*.json` (poses, intrinsics, known entries, bones) plus `.sync`. Used by `--calibration FILE` only if camera names and resolutions match. Drift check by epipolar error. | `calibrate_online.py` |

## Acceptance: what must be visible

| Evidence | Shown as |
|---|---|
| Projection accuracy | Reprojection error per camera and per node over time (rolling plot, per camera) |
| Unprojection | Rays per camera, triangulated points, ray-to-point miss |
| Uncertainty | 2σ ellipsoids per node; covariance trace and depth sd falling over time |
| Skeleton consistency | Bone-length variation over time |
| Ground truth | Entered against estimated baseline length and direction |
| Camera model | Intrinsics source per camera |
| Timing | Per-camera delay and paired-frame gap |

The covariance excludes calibration error. A wrong pose shows in reprojection and bone lengths, not in the covariance.

## Off-the-shelf alternatives (proposal — not yet accepted)

Survey to avoid reinventing standard geometry while keeping only genuine research contributions. **No code will be replaced until Nicklas accepts.**

| Module | Off-the-shelf alternative | Fit (board-free · N-cam · online · shared bones · uncertainty) | Licence & install cost | Recommendation |
|---|---|---|---|---|
| `camgeom.py` (8-pt RANSAC `E`, cheirality, DLT) | **OpenCV** (`findEssentialMat` 5-pt/USAC, `recoverPose`, `triangulatePoints`) | Yes · pairwise (we chain N) · stateless · no · inlier mask only | Apache-2.0; **already installed** (`opencv-python`) | **Adopt / wrap OpenCV** for `E`, pose recovery and triangulation; keep our degeneracy/bootstrap verdict wrapper. 5-pt + USAC is better conditioned than hand-rolled 8-pt. |
| `intrinsics.py` (Zhang board + radial undistort + `FOV_TABLE`) | **OpenCV** (`calibrateCamera`, `undistortPoints`) | Board-only · per-cam · offline · no · std-dev vectors | Apache-2.0; **already installed** | **Wrap OpenCV** for checkerboard & undistortion; **keep** `FOV_TABLE` + `guess_intrinsics` + JSON identity store. |
| `calibrate_online.py` (sparse BA + shared bones + verdict gate) | **`scipy.optimize.least_squares`** (already used) · **GTSAM** (iSAM2) · **`pyceres`** · **`pycolmap`** · **`aniposelib`** | `scipy`: generic sparse BA. `gtsam`: incremental iSAM2 + `Marginals` + custom bone factors. `pycolmap`: SIFT image features, not 2D keypoints. `aniposelib`: batch, board-first, no covariance. | `scipy`: BSD-3 (**installed**). `gtsam` 4.3.0: BSD, `cp312` x86_64/aarch64 wheels. `pyceres` 2.6: Apache-2.0, x86_64 wheel. `pycolmap` 4.2.1: BSD-3, x86_64 only. `aniposelib` 0.8.0: BSD, pulls `opencv-contrib-python` (conflicts with `opencv-python`), `jax`, `numba`. | **Keep ours** (already uses `scipy` sparse BA) for articulated hand-bone BA + verdict gate (board-free research contribution). **Evaluate GTSAM** only if real cameras need faster incremental solves or multi-joint factor graphs. Reject `pycolmap` (image features), `aniposelib` (dep conflict/batch), `freemocap` (AGPL-3.0+), `pose2sim` (`opensim` + `PySide6`). |
| `fuse3d.py` (iterated EKF, 3D posterior + `depth_sd`) | **GTSAM** (sliding-window factor graph) · `aniposelib` / `pose2sim` (offline smoothing) | `gtsam`: yes, factor graph + marginals. `aniposelib`/`pose2sim`: offline batch, no online covariance. | `gtsam`: BSD wheel. | **Keep ours** — online probabilistic 3D inference with explicit covariance is the core research contribution. Revisit GTSAM when adding cross-joint kinematic factors. |
| `audio_sync.py` & `calibsync.py` (GCC-PHAT + video clap A/V lag) | **`scipy.signal`** (already used) · **`syncstart`** | `scipy.signal`: building blocks. `syncstart`: offline file pairs only, no live stream or A/V hand-clap lag. | `scipy`: BSD-3 (**installed**). `syncstart` 1.1.1: MIT, pulls `matplotlib`. | **Keep ours** — ~150 lines wrapping `scipy.signal` with live ring buffer + A/V latency + `.sync` sidecar. |

*Verification notes:* PyPI JSON API verified on 2026-12-27 for licences, Python 3.12 Linux wheels, and dependencies (`opencv-python` 5.1.0.95, `scipy` 1.18.1, `pycolmap` 4.2.1, `gtsam` 4.3.0, `pyceres` 2.6, `aniposelib` 0.8.0, `freemocap` 1.8.2, `pose2sim` 0.10.51, `syncstart` 1.1.1). *Not verified from primary source:* exact `aniposelib.cameras` regulariser names, whether `pyceres`/`pycolmap` Python bindings expose covariance, and exact paper venues for prior board-free pose calibration work (Puwein et al. ACCV 2014; Takahashi et al. CVPRW 2018; Karashchuk et al. *Anipose* Cell Reports 2021).

## Status

| Part | State |
|---|---|
| Geometry, intrinsics, online calibration, 3D fuser | built, synthetic only |
| `C` screen, in-app pane (`:calib`), proof panel, clap sync, thumbnails | built, synthetic only; screenshots checked by eye |
| App wiring (`--calibration`, `.sync`, 2D fallback on fuser error) | built, synthetic only |
| Per-camera reprojection plot (`calibproof.ReprojPlot`, `1350576`) | built, synthetic only; `test_f` screenshot reviewed (minor vertical squeeze on bone bars being tightened; `:calib` pane height check pending) |
| Off-the-shelf survey (above) | proposed; nothing replaced until accepted |
| Real two-camera, microphone and clap run | **not done** |

## First live test

Use two separate webcams, for example `0` with `4` or `6`. Not `0` with `2`: they are nearly co-located and the IR strobes.

1. `uv run kinetic`, press `C`; toggle two cameras with `1`–`9`; both thumbnails must appear.
2. `Z`, clap three times where both see your hands. `timing:` must show offsets and a small paired gap.
3. Sweep one hand slowly, **near and far** as well as sideways, until the verdict is `agree`. If not, note the reason lines.
4. `T` for the proof panel, `U` cycles projection, unprojection and both.
5. Optional: `B`, then `<cam> <metres> [deg]`, to compare with your measured baseline.
6. `S` to save, quit, then `uv run kinetic --calibration <FILE> --camera <a,b>`. The HUD must say `fusion: 3D (calibrated)`.

Report: devices that opened, sync offsets and gap, frames to `agree` (or the reasons), median reprojection error, bone-length variation, and whether 3D feels steadier than 2D.

## Gaps and open questions

- Nothing real yet. C930e failed to open at OpenCV index 4 once.
- `CairnCalibrator` does not yet enable focal refinement or bone lengths by default; a wrong field-of-view entry (Trust, Integrated) can stall calibration. Note: enabling `refine_focal=True` + `set_bones(HAND21.edges)` passed all 62 synthetic tests accurately, but dense `pinv(JᵀJ)` in `_refine_focal_result` slowed `test_f` from ~11 s to 94 s — holding off enabling by default until Nicklas decides on the off-the-shelf proposal.
- Per-node view-dependent bias and radial distortion (C930e at 90° diagonal) are not modelled.
- No bone factor inside `Fuser3D`; the fusion view still draws 2D ellipses.
- Should landmark noise be estimated per node and view from real data?
