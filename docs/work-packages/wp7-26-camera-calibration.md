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

## Off-the-shelf baseline (direction from Nicklas, 2026-12-27)

Use established off-the-shelf routines as the baseline; keep our own code only where it is the research contribution.

| Module | Off-the-shelf alternative | Fit (board-free · N-cam · online · shared bones · uncertainty) | Licence & install cost | Decision / proposal |
|---|---|---|---|---|
| `camgeom.py` (8-pt RANSAC `E`, cheirality, DLT) | **OpenCV** (`findEssentialMat` 5-pt/USAC, `recoverPose`, `triangulatePoints`) | Yes · pairwise (we chain N) · stateless · no · inlier mask only | Apache-2.0; **already installed** (`opencv-python`) | **Adopt / wrap OpenCV** for `E`, pose recovery and triangulation; keep our degeneracy/bootstrap verdict wrapper. |
| `intrinsics.py` (Zhang board + radial undistort + `FOV_TABLE`) | **OpenCV** (`calibrateCamera`, `undistortPoints`) | Board-only · per-cam · offline · no · std-dev vectors | Apache-2.0; **already installed** | **Wrap OpenCV** for checkerboard & undistortion; **keep** `FOV_TABLE` + `guess_intrinsics` + JSON identity store. |
| `calibrate_online.py` (sparse BA + shared bones + verdict gate) | **`scipy.optimize.least_squares`** (already used) · **GTSAM** (iSAM2) · **`pyceres`** · **`pycolmap`** · **`aniposelib`** | `scipy`: generic sparse BA. `gtsam`: incremental iSAM2 + `Marginals` + custom bone factors. `pycolmap`: SIFT image features, not 2D keypoints. `aniposelib`: batch, board-first, no covariance. | `scipy`: BSD-3 (**installed**). `gtsam` 4.3.0: BSD, `cp312` x86_64/aarch64 wheels. `pyceres` 2.6: Apache-2.0, x86_64 wheel. `pycolmap` 4.2.1: BSD-3, x86_64 only. `aniposelib` 0.8.0: BSD, conflicts with `opencv-python` (`opencv-contrib-python`, `jax`, `numba`). | **Keep ours** (`scipy` sparse BA) for articulated hand-bone BA + verdict gate (board-free research contribution). **Evaluate GTSAM** only if real cameras need faster incremental solves or multi-joint factor graphs. Reject `pycolmap`, `aniposelib`, `freemocap` (AGPL-3.0+), `pose2sim` (`opensim` + `PySide6`). |
| `fuse3d.py` (iterated EKF, 3D posterior + `depth_sd`) | **GTSAM** (sliding-window factor graph) · `aniposelib` / `pose2sim` (offline smoothing) | `gtsam`: yes, factor graph + marginals. `aniposelib`/`pose2sim`: offline batch, no online covariance. | `gtsam`: BSD wheel. | **Keep ours** — online probabilistic 3D inference with explicit covariance is the core research contribution. Revisit GTSAM for cross-joint kinematic factors. |
| `audio_sync.py` & `calibsync.py` (GCC-PHAT + video clap A/V lag) | **`scipy.signal`** (already used) · **`syncstart`** | `scipy.signal`: building blocks. `syncstart`: offline file pairs only, no live stream or A/V hand-clap lag. | `scipy`: BSD-3 (**installed**). `syncstart` 1.1.1: MIT, pulls `matplotlib`. | **Keep ours** — ~150 lines wrapping `scipy.signal` with live ring buffer + A/V latency + `.sync` sidecar. |

*Verification notes:* PyPI JSON API verified on 2026-12-27 for licences, Python 3.12 Linux wheels, and dependencies (`opencv-python` 5.1.0.95, `scipy` 1.18.1, `pycolmap` 4.2.1, `gtsam` 4.3.0, `pyceres` 2.6, `aniposelib` 0.8.0, `freemocap` 1.8.2, `pose2sim` 0.10.51, `syncstart` 1.1.1). *Not verified from primary source:* exact `aniposelib.cameras` regulariser names, whether `pyceres`/`pycolmap` Python bindings expose covariance, and exact paper venues for prior board-free pose calibration work (Puwein et al. ACCV 2014; Takahashi et al. CVPRW 2018; Karashchuk et al. *Anipose* Cell Reports 2021).

## WP7.26b: Static background features in BA (next — run first real test first if time allows)

**Why this removes multi-hand calibration ambiguity:** Static background features recover camera extrinsics `(R, t)` (up to scale) purely from the rigid room, independent of hand or person identity. Once those extrinsics exist, `assoc3d` resolves any multi-instance target (two hands, full body, face) geometrically via epipolar/reprojection error and edge-length consistency — so calibration does **not** need to ignore two-hand frames.

- **Extractor & matcher:** OpenCV `SIFT` (or `ORB` for lower CPU) on grayscale frames — gradient descriptors tolerate webcam colour-profile and noise differences. Mask out detected hand/person boxes. Match per RGB camera pair with Lowe ratio test (0.75) + mutual check + `cv2.findEssentialMat` RANSAC. All frames, descriptors, and matches stay in memory only (nothing written to disk).
- **How factors enter `calibrate_online` BA:** Each matched static background point `k` adds one shared 3D point `X_bg[k]` (rigid across frames, zero clock-skew sensitivity) and standard 2D pixel reprojection residuals `proj(K_c (R_c X_bg[k] + t_c)) - y_ck` into the existing sparse `scipy.optimize.least_squares` problem (`soft_l1` loss), alongside moving pose-graph 3D points and shared rigid edge lengths. Run extraction on a few static frames at calibration start, not at 30 Hz.
- **Status (Cairn, 2026-12-27, synthetic only):** `interface/bgfeatures.py` (`BackgroundMatcher.extract/match`; RGB only, hand boxes masked with a margin, ratio test, mutual check, essential-matrix RANSAC; blank wall gives zero inliers and reasons, no exception) and `OnlineCalibrator.add_background_matches(cam_a, cam_b, uv_a, uv_b)` (one camera must be the reference; matches become 20-point pseudo-frames with negative ids that enter the same solve and sparse BA, never count as hand frames or form bones). Tests in `tests/test_bgfeatures.py` render a textured room with depth structure: with zero hand frames the pair pose is recovered to about 1.5° rotation and 3° direction, ORB works, and background refines alongside hand frames. Finding: a nearly planar background (one wall) is not enough; `calibrate` correctly flags it (little parallax, planar) and gives a wrong direction, so the verdict stays non-`agree` there. Scale: background-only pairs are up to scale and are tied together across cameras only by shared points (hand frames) or a known baseline/bone. Not yet run on real frames.
- **Persistent temporal + geometric track pairing (implemented, synthetic only — works without background features):** Calibration does **not** skip two-hand frames or require background features to disambiguate instances. `assoc3d.Tracker2D` + `assoc3d.TrackPairer` (wired into `calibview.LiveFeed`) maintain persistent per-camera 2D track IDs across frames (independent of detector order or handedness labels) and accumulate evidence for each cross-camera track pairing over a sliding window:
  1. **Before calibration:** temporal motion-energy coincidence (`speed + pose_rate`) and scale-invariant Pearson correlation between each pair of 2D trajectories. One hand moving + one still, or two hands moving differently, resolves the joint assignment cleanly; both hands still or moving identically gives zero margin and stays `undecided`.
  2. **Once rough calibration exists:** adds `pair_cost` (epipolar/reprojection error + cheirality + rigid edge-length consistency), which resolves even completely still targets.
  3. **Undecided buffering & loop-closure revision:** frames of `undecided` pairings are buffered and kept out of BA until best-vs-second-best assignment margin exceeds `decide_margin`. If later evidence flips the decided pairing by `>= revise_margin`, `TrackPairer` revises (`revised=True`), resets the calibrator, and replays the re-assigned historical buffer.
  4. **Verification (synthetic only):** `tests/test_assoc3d.py` (one moving/one still, both moving differently, both still & identical motion stay undecided, mid-sequence swap revision, rough calibration on still hands), `tests/test_calibview.py`, and real-entry-point UI E2E `tests/test_ui_e2e.py::test_j_two_hands_temporal_pairing_calibrates_from_scratch` (screenshots checked by eye).
- **Accepted targets and edge-set selection:** Calibration and `assoc3d` are pose-graph agnostic over any `Skeleton(n, edges)` from `graph.py`:
  - **Hands (`HAND21`, 21 nodes):** all 20 finger/palm edges are rigid (`edge_sigma ≈ 0.15–0.25`).
  - **Full body (`MP_POSE33`, 33 nodes):** limb, shoulder, and pelvis segments are rigid (`edge_sigma ≈ 0.20`); deformable torso/spine and head-to-shoulder edges use wide variance or are excluded.
  - **Face (`N_FACE`):** rigid cranial / inter-ocular / nose-bridge edges are rigid; mouth, jaw, and brow edges are excluded (`edge_sigma = inf`) so expression does not bias calibration.
- **Synthetic test:** Project rigid room corners + a nearly planar moving hand (and two-hand frames) into 2–3 cameras with perturbed initial `K` (e.g. 50° guess for a 60° camera); assert that adding static background factors reduces pose error and `focal_sd_px` relative to pose-graph-only and lets two-hand frames refine calibration immediately.
- **Caveats & deferrals:**
  - *Textured background needed:* SIFT/ORB fails on blank walls, curtains, or uniform lighting; falls back cleanly to single-instance bootstrap.
  - *Wide baseline (>45–60°):* classical gradient descriptors degrade under strong foreshortening (would need a learned matcher later if wide room layouts fail).
  - *RGB↔IR pairs:* skip classical feature matching across spectra; rely on pose-graph bootstrap.
  - *No metric scale:* static room features still recover extrinsics only up to global scale; metric scale requires a known baseline (`B`) or known target dimension.
  - *Deferred:* 3D Gaussian splatting (heavy, lighting drift), wall QR/ArUco markers, and camera colour-profile calibration.

## WP7.26c: Calibrated multi-instance pose-graph association (implemented, synthetic only)

Live 3D fusion is **pose-graph agnostic** (`src/kineticcomputing/interface/assoc3d.py`, `3b55830`) — working identically for one or two hands, full body (`MP_POSE33`), face, or any `Skeleton(n, edges)` from `graph.py`, rather than picking one hand independently per camera. During calibration, `Tracker2D` + `TrackPairer` resolve multi-instance pairing over time via temporal motion correlation and (once rough poses exist) geometric `pair_cost`, without skipping two-hand frames.

- **Edge length generalizes bone length:** Every rigid anatomical edge `e = (u, v) ∈ E` (finger bones, limb segments, cranial face edges) has a shared length `L_e`. Non-rigid edges (mouth opening, torso flex) carry a larger length variance `σ_e` (or `inf` to exclude), so one edge-length factor covers hands, bodies, and faces uniformly.
- **Graph-agnostic `M × M` cross-camera association (`assoc3d.pair_cost` + `MultiFuser3D`):** Given `M` detected instances of a graph in each camera, solves `scipy.optimize.linear_sum_assignment` using:
  1. Mean DLT reprojection error + cheirality across shared visible nodes.
  2. Edge-length consistency over the graph's rigid edges `E` (weighted by `edge_sigma`).
  3. 3D distance to each active track's constant-velocity predicted `Fuser3D` state (with cross-camera swap verification).
  4. Optional estimator label (e.g. handedness for hands; empty for body/face) as a soft tie-breaker only.
- **Per-instance `Fuser3D(n)` tracks:** Maintains one `Fuser3D(n)` per active instance slot, wired into `MultiCamHandInput` (`sources.py`).
- **Verification (synthetic only):** Unit tests (`tests/test_assoc3d.py`: `HAND21` swapped order + flipped labels, unlabelled `MP_POSE33`, `edge_sigma`, partial occlusion, `MultiCamHandInput`) and UI E2E (`tests/test_ui_e2e.py::test_i_two_hands_calibrated_tracks_both_without_cross_fusion`, `d510853`, screenshot checked by eye).

## Status

| Part | State |
|---|---|
| Geometry, intrinsics, online calibration, 3D fuser | built, synthetic only |
| `C` screen, in-app pane (`:calib`), proof panel, clap sync, thumbnails | built, synthetic only; screenshots checked by eye |
| App wiring (`--calibration`, `.sync`, 2D fallback on fuser error) | built, synthetic only |
| Multi-instance pose-graph association (`assoc3d.MultiFuser3D`, WP7.26c) | built, synthetic only (`tests/test_assoc3d.py` + `test_i` UI E2E, screenshot checked); wired into `MultiCamHandInput` |
| Persistent temporal + geometric track pairing (`assoc3d.Tracker2D`, `TrackPairer`, `calibview.LiveFeed`) | built, synthetic only (`tests/test_assoc3d.py`, `tests/test_calibview.py`, `test_j` UI E2E, screenshots checked by eye) |
| Static background features in BA (WP7.26b: `bgfeatures.py`, `OnlineCalibrator`) | core + BA built by Cairn (`d0213b8`, synthetic only); `LiveFeed` + `C`-screen wiring next |
| Per-camera reprojection plot (`calibproof.ReprojPlot`, `1350576`, `24e75a1`, `4786f0d`, `44ccd9d`) | built, synthetic only; verified by eye on `C` screen and `:calib` pane |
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
