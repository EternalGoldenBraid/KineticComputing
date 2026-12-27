---
parent: research/kinetic-interface
nav: "7.26 Multi-camera calibration"
status: proposed
owner: Helm (coordination); Cairn (geometry), Vernier (view, checks), Moss (app)
date: 2026-12-27
---

# WP7.26: Multi-camera calibration and 3D fusion

Design page for calibrating several cameras and fusing their landmarks. The debug view, the build log and each module's status stay on [WP7.25](/work-packages/wp7-25-calibration-debug). Everything below is a proposal unless it says built; nothing has been verified on real cameras.

## Why

Two-camera fusion so far was a 2D map between images, a flat-plane shortcut with no camera geometry. It cannot give depth, and nothing showed that two real cameras agree. The aim is to calibrate the cameras, then fuse their landmarks in 3D, with the uncertainty and the evidence of accuracy visible on screen.

## Decisions from the review (Nicklas, 2026-12-27)

Proposals until Nicklas accepts them in review.

1. **Calibrate, then fuse.** Per-camera 2D pose estimation stays. The calibrated cameras triangulate each landmark, so depth comes from geometry. Image stitching is rejected: it is valid only for pure rotation or a plane.
2. **No metric scale needed now.** The geometry is up to scale (one global scale, the reference baseline = 1). A known length, such as a measured bone length or the baseline, is an optional prior.
3. **The moving hand is a calibration target.** A hand and a checkerboard are both known-structure targets; the difference is noise and rigidity, not kind. Bone lengths are unknown-but-constant parameters shared across all frames inside the bundle adjustment. A checkerboard stays an optional, precise cross-check.
4. **Landmark mismatch is acceptable if shown.** The "same" node seen by two cameras is not exactly the same 3D point. That is fine as long as the uncertainty is visualised.
5. **Known geometry as ground truth.** Nicklas knows how the cameras are positioned. He can enter the baseline (and optionally the angle) for the `C` screen to show entered against estimated.

## Method

1. **Matches:** the same landmark index in two cameras, paired by capture stamp (nearest within 40 ms, on the common clock from the clap sync).
2. **Intrinsics:** a spec field of view per camera model, or a checkerboard per device; focal length refinable in the bundle adjustment, flagged weakly determined. V4L2 exposes no focal length.
3. **Extrinsics:** essential matrix with RANSAC, cheirality, triangulation, then a sparse bundle adjustment over all poses, 3D points and the shared bone lengths. Any number of cameras against one reference.
4. **Fusion:** `Fuser3D`, an iterated EKF with a projection factor per camera, a dynamics prior and a wide initial prior that shrinks with observations.
5. **Persistence:** results saved per camera set under `data/calibration/` with device identity; a drift check against live error.

## What must be visible (acceptance)

| Evidence | Shown as |
|---|---|
| Projection accuracy | Reprojection residual per camera and per node, over time |
| Unprojection | Back-projected rays per camera, where they meet, ray-to-point distance |
| Uncertainty | Covariance ellipsoid per node, covariance trace and depth sd falling over time |
| Skeleton consistency | Triangulated bone lengths over time, constant if calibrated correctly |
| Ground truth | Entered against estimated baseline length and direction, with the error |
| Camera model | Intrinsics source per camera (spec, checkerboard, guess) |

The covariance does not include calibration error: a wrong pose shows in the reprojection and the bone lengths, not in the covariance. Shrinking covariance alone is not evidence.

## Status

| Part | State |
|---|---|
| Geometry: `camgeom.py` (intrinsics, essential matrix, triangulation, reprojection, verdict) | built, synthetic only |
| Online N-camera calibration and persistence: `calibrate_online.py` | built, synthetic only |
| 3D fuser: `fuse3d.py` | built, synthetic only |
| Calibration screen (`C`), in-app pane `:calib`, camera feed, UI driver | built, synthetic only |
| Wiring `--calibration` into the app | built, 3D path only tested synthetically |
| Unprojection view, live covariance, bone-length strip, baseline input | in progress (Vernier, Cairn) |
| Known-baseline constraint, bone-length parameters in the bundle adjustment, spec FOV table, checkerboard intrinsics | in progress (Cairn) |
| Any real two-camera run | not done |

## Open questions

- Which two real cameras for the first test (the Integrated Camera's RGB and IR have almost no baseline).
- Whether the hand-based calibration agrees with a checkerboard one.
- Whether recalibration should update the running 3D fuser (`set_pose`) without a restart.
- Whether landmark noise should be estimated per node and per view.
- Per-camera lens distortion: not modelled yet.
