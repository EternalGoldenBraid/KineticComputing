---
parent: research/kinetic-interface
nav: "7.26 Multi-camera calibration"
status: proposed
owner: Plumb (calibration owner); Cairn (geometry), Vernier (view, checks), Moss (app); Helm (WP7 lead)
date: 2026-12-27
---

# WP7.26: Multi-camera calibration and 3D fusion

Design page for calibrating several cameras and fusing their landmarks. The module inventory, build log and synthetic findings stay on [WP7.25](/work-packages/wp7-25-calibration-debug). Everything below is a proposal unless it says built; **nothing has been verified on real cameras**.

## Why

Two-camera fusion so far was a 2D map between images, a flat-plane shortcut with no camera geometry. It cannot give depth, and nothing showed that two real cameras agree. The aim is to calibrate the cameras, then fuse their landmarks in 3D, with the uncertainty and the evidence of accuracy visible on screen.

## Decisions from the review (Nicklas, 2026-12-27)

Proposals until Nicklas accepts them in review.

1. **Calibrate, then fuse.** Per-camera 2D pose estimation stays. The calibrated cameras triangulate each landmark, so depth comes from geometry. Image stitching is rejected: it is valid only for pure rotation or a plane.
2. **No metric scale needed now.** The geometry is up to scale (one global scale, the reference baseline = 1). A known length, such as a measured bone length or the baseline, is an optional prior.
3. **The moving hand is a calibration target.** A hand and a checkerboard are both known-structure targets; the difference is noise and rigidity, not kind. Bone lengths are unknown-but-constant parameters shared across all frames inside the bundle adjustment. No checkerboard is required (Nicklas has none; intrinsics start from the spec-FOV table, with optional focal refinement).
4. **Landmark mismatch is acceptable if shown.** The "same" node seen by two cameras is not exactly the same 3D point. That is fine as long as the uncertainty is visualised.
5. **Known geometry as ground truth.** Nicklas knows how the cameras are positioned. He can enter the baseline (and optionally the angle) for the `C` screen to show entered against estimated.

## Method

1. **Matches:** the same landmark index in two cameras, paired by capture stamp (nearest within 40 ms, on the common clock from the clap sync).
2. **Intrinsics:** a spec field of view per camera model (`intrinsics.FOV_TABLE`), with optional focal-length refinement in the bundle adjustment (flagged weakly determined if poorly constrained). V4L2 exposes no focal length.
3. **Extrinsics:** essential matrix with RANSAC, cheirality, triangulation, then a sparse bundle adjustment over all poses, 3D points and shared bone lengths. Any number of cameras against one reference.
4. **Fusion:** `Fuser3D`, an iterated EKF with a projection factor per camera, a dynamics prior and a wide initial prior that shrinks with observations.
5. **Persistence:** results saved per camera set under `data/calibration/` with device identity (`.json` + `.sync`); a drift check against live epipolar error.

## What must be visible (acceptance)

| Evidence | Shown as |
|---|---|
| Projection accuracy | Reprojection residual per camera and per node, over time |
| Unprojection | Back-projected rays per camera, where they meet, ray-to-point distance |
| Uncertainty | Covariance ellipsoid per node, covariance trace and depth sd falling over time |
| Skeleton consistency | Triangulated bone lengths over time, constant if calibrated correctly |
| Ground truth | Entered against estimated baseline length and direction, with the error |
| Camera model | Intrinsics source per camera (spec table, refined, guess) |
| Timing | Per-camera clap-sync delay and paired frame gap |

The covariance does not include calibration error: a wrong pose shows in the reprojection and the bone lengths, not in the covariance. Shrinking covariance alone is not evidence.

## Status

| Part | State |
|---|---|
| Geometry: `camgeom.py`, `intrinsics.py` (spec-FOV table, essential matrix, triangulation, reprojection, verdict) | built, synthetic only |
| Online N-camera calibration and persistence: `calibrate_online.py` (sparse BA, shared bones, focal refinement, ground-truth check) | built, synthetic only |
| 3D fuser: `fuse3d.py` | built, synthetic only |
| Calibration screen (`C`), in-app pane (`:calib`), proof panel (`T`/`U`/`B`), clap sync (`Z`), live thumbnails (`V`/`M`) | built, synthetic only; 3-camera `test_h` and proof-panel `test_f` screenshots verified by eye |
| App wiring: `--calibration FILE`, `.sync` reload, 3D fuser fallback to 2D | built, synthetic only |
| Any real two-camera / mic / clap run | **not done** |

## First live test (for Nicklas)

**Setup:** Use two separate webcams (for example Integrated RGB `0` + C930e `4` or Trust `6`). Do not pair Integrated RGB `0` + Integrated IR `2` for the first test: they are nearly co-located (tiny baseline) and IR strobes (~50% frames missing, ~20 fps).

1. **Open calibration:** run `uv run kinetic` and press `C`.
2. **Enable two cameras:** press `1`–`9` to toggle the two cameras on. Confirm both live thumbnails appear (`V` hides/shows, `M` mirrors).
3. **Time-sync with claps:** press `Z` and clap 3 times cleanly where both cameras see your hands. Check that `timing:` updates with per-camera ms offsets and a small paired gap.
4. **Calibrate with hand motion:** move one hand slowly across the shared view, sweeping **near and far in depth** as well as left/right/up/down, until the second camera leaves `calibrating` (`n >= 25`, non-planar, parallax >= 2 deg, rotation sd <= 2 deg). If it stays `calibrating` or flips to `disagree`, note the reason lines under the camera row.
5. **Check the proof:** press `T` (proof panel) and `U` (cycle projection / unprojection / both). Inspect the back-projected rays, ray miss distances, reprojection error, and bone-length CV.
6. **Optional ground-truth baseline:** press `B` and type `<cam> <metres> [deg]` (e.g. `2 0.45 0`), then press Enter to compare entered vs estimated direction.
7. **Save and run 3D fusion:** press `S` to save (`data/calibration/calib-*.json` + `.sync`), exit, and launch `uv run kinetic --calibration <FILE> --camera <a,b>`. Confirm the HUD shows `fusion: 3D (calibrated)` and press `Y` (or `:calib`, `[`, `]`) to inspect the in-app pane.

**What to report back:** which device indices opened, clap-sync offsets and paired gap, frames to `agree` (or the reason lines if it did not), median `reproj_px` and bone-length CV, and whether 3D fusion feels steadier or jumpier than 2D.

## Known gaps

1. Nothing run with real cameras, microphones, or claps yet.
2. Per-node view-dependent bias is not modelled.
3. No bone-length factor inside `Fuser3D` (it would couple nodes).
4. Fusion view still draws 2D ellipses rather than 3D ellipsoids.
5. Hardware quirks noted: C930e failed to open at OpenCV index 4 once; Integrated IR strobes (~50% frames missing, ~20 fps).
6. `CairnCalibrator` does not yet enable `refine_focal=True` or `set_bones(HAND21.edges)` by default; real cameras with unverified FOV table entries (Trust, Integrated Camera) may stall if their true FOV differs significantly from the assumed value.

## Open questions

- Whether recalibration should update the running `Fuser3D` (`set_pose`) without a restart.
- Whether landmark noise should be estimated per node and per view from real data.
- Whether per-camera radial lens distortion needs modelling for wide-FOV webcams (e.g. C930e at 90 deg diagonal).
