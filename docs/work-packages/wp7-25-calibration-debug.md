---
parent: research/kinetic-interface
nav: "7.25 Camera calibration debug view"
status: proposed
owner: Helm (coordination); Cairn (geometry), Vernier (view and checks)
date: 2026-12-26
---

# WP7.25: Camera calibration debug view

Proposal from Nicklas, 2026-12-26: "I don't buy it that it's working." Fusion so far is a 2D similarity or homography between camera images (`fuse.py`, `fuse_online.py`). It has no camera geometry and was only verified on synthetic data and on frame rates. Nothing yet shows that two real cameras agree.

## Goal

A debug view that makes calibration and matching visible, with the cameras placed in a common scene by their extrinsics.

## Proposal

**View (standalone window, own files, numbers only, no camera frames saved or shown):**
- Scene: each camera drawn as a frustum at its estimated pose (R, t), the matched hand or body keypoints triangulated into 3D, and the rays from each camera to its observed points.
- Matching: the same keypoint as seen by each camera, side by side as normalised 2D points with residual lines to the reprojected position of the joint estimate; per-camera reprojection error (px or normalised) over time.
- Calibration state: online-mapping fit (residual, jumps), the current intrinsics guess and its source, the extrinsics with uncertainty, and a plain "agree / disagree" verdict.

**Geometry (Cairn):**
- Intrinsics: start from a field-of-view guess (or a checkerboard if wanted), refined later.
- Extrinsics: relative pose of two cameras from matched keypoints (essential matrix on hand and body points, scale from a known hand or bone length, or from MediaPipe's metric world landmarks).
- Reprojection error as the honesty metric, reported per camera and per node.

## Open questions

- Intrinsics: guess, checkerboard, or estimate from motion.
- Whether the extrinsics feed `fuse_joint` in place of the 2D mapping.
- Scale: from bone length or world landmarks.

## Geometry model (Cairn, 2026-12-26)

`interface/camgeom.py`, tests in `tests/test_camgeom.py`. Pure numpy, numbers only. Camera 1 is the world frame, `x2 = R X + t`.

- `intrinsics(w, h, hfov_deg=60, f=None)` gives K from a field-of-view guess (principal point at the centre, square pixels).
- `calibrate(K1, K2, frames, scale=((i, j, length_m), ...))` takes `frames = [(pts1_px, pts2_px, ok|None)]`, the same node index in both cameras. It runs RANSAC 8-point on normalised points, resolves the four-fold ambiguity by cheirality, triangulates by DLT, and optionally fixes scale from node pairs of known length (hand bones). Without `scale`, `|t| = 1`.
- Returns `Calibration` with `pose1`, `pose2` (`CameraPose(R, t, K)`, `.project`, `.centre`), `points` (3D), median reprojection error per camera in px and normalised, the median epipolar (Sampson) distance, `per_node_px`, `rotation_sd_deg` and `direction_sd_deg` (bootstrap over frames), `verdict` (`agree` / `disagree`) and `reasons`.
- Degenerate cases are flagged, not hidden: little parallax (near pure rotation), nearly planar points (3D singular-value ratio and the conditioning of the 8-point system), too few matches, high reprojection error, unstable rotation across the bootstrap, and no bootstrap with a single frame.

Caveat: the essential matrix is fitted to the same points it is tested on, so a small reprojection error shows self-consistency, not truth. The bootstrap spread and the degeneracy flags carry the honesty. Verified on synthetic scenes only (known pose recovered to about 1.5 deg rotation and 4 deg baseline direction at 0.5 px noise); no real two-camera data yet. The thresholds (3 px, 2 deg parallax, 3e-3 conditioning) are initial guesses. Intrinsics from a FOV guess bias the result; a checkerboard or self-calibration is the next refinement.

## Status (Vernier, 2026-12-26)

**Built, synthetic-checked only (measured nothing on real hands yet):**
- `interface/calib_check.py`: the 2D check that can be trusted today. A map IR to RGB is fitted on the five calibration holds with all 21 nodes, and the held-out still and move pairs give the per-node residual in RGB pixels, next to the palm length and the own jitter of each camera. Verdict "agree" is a **hypothesis** threshold: median residual at most 10 % of the palm length. Blind spots: a planar map cannot follow depth changes between the views (parallax), and both cameras run the same landmark model, so shared errors are invisible.
- `interface/calibrun.py`: `CalibRun`, a guided paired recording for the app (the `:calib` command and key `k` in `kinetic-tui`, same pattern as `:sync`). The app feeds landmarks only; the run walks the `fuse_bench` protocol, shows the prompt and countdown, and reports the verdict.
- Offline: `uv run python -m kineticcomputing.interface.calib_check data/hand/fuse1.jsonl`.

- `interface/calibview.py`: the camera-selection screen. Cameras as frustums on a grid or sphere (key L), toggling one starts calibration and eases its frustum to the estimated pose, verdict and uncertainty per camera, a saved-calibrations list (match mark, load, start fresh, save, path, auto-save on exit) and the `drift_check()` warning. `run_camera_select(devices) -> indices` for the launcher. Built against the `OnlineCalibrator` interface; a `FakeCalibrator` stands in until `calibrate_online.py` lands, so the geometry on screen is synthetic. Demo: `uv run python -m kineticcomputing.interface.calibview --demo`.

**Open:** the app wiring of `:calib` (Moss: `app.py`, `sources.py`); the standalone view (`kinetic-calib`) waits for Cairn's `camgeom.py`.

## Camera selection as the calibration view (Nicklas, 2026-12-26)

Key `C` in the start menu opens camera selection, which is the camera view itself: a scene where the N detected cameras start uniformly distributed (on a square or on a sphere, a switchable layout) with no calibration. Toggling a camera on starts online calibration for it, so its frustum moves from the placeholder to its estimated pose as matches accumulate, and the verdict and uncertainty are shown per camera. Calibration is for any number of cameras (0..N), against a reference camera, not only pairs. Proposal, not implemented.

### Online N-camera calibration and persistence (Cairn, 2026-12-26)

`interface/calibrate_online.py`, tests in `tests/test_calibrate_online.py`.

- `OnlineCalibrator(K_list, ref=0)`: `add_camera(i, K=None)`, `remove_camera(i)`, `set_identity(i, label, width, height, index)`, `set_intrinsics(i, K, source)`, `update(t, {cam: (pts_px (N,2), ok|None)}) -> kept`, `state() -> {cam: {pose, calibrated, placeholder, verdict, reasons, n_frames, reproj_px, rotation_sd_deg, direction_sd_deg, K_source, identity, loaded}}`, `layout(kind, n)`.
- A bounded window of diverse frames (near-duplicates dropped, the most redundant frame evicted). Every few accepted frames each camera is solved against the reference with `camgeom.calibrate`, put on one scale (lowest calibrated camera has |t| = 1, or metric with `scale=`), then refined by a sparse bundle adjustment over all poses and shared 3D points. Adding a camera solves only that camera.
- Until a camera has a pose, `state()` gives a placeholder from `layout('sphere'|'square', n)` with `placeholder=True`, `verdict=`pending`` (no frames) or `calibrating` (frames but no defined solve yet: fewer than 30 matches or a runaway solve; `reproj_px` and the spreads are NaN, never garbage).
- `save(path=None)` / `OnlineCalibrator.load(path)`: JSON with poses, K and its source, scale, verdicts, uncertainty, and a camera identity (label, resolution, index); no frames. Default `data/calibration/calib-<identities>-<date>.json` (gitignored). `identity_matches(saved, devices)` maps saved cameras to detected devices (same label and resolution) so a file is not applied to another setup. `drift_check()` returns `'ok'` or `'moved?'` from the live epipolar error under the loaded pose against the saved one.
- Cameras sharing a device label with the reference are flagged `disagree` (tiny baseline).

Caveats: synthetic only. Per-camera pairwise scales are tied together through shared 3D points, so scale consistency depends on enough frames where several cameras see the same nodes. The epipolar drift check cannot see a shift along the epipolar lines (a turn about the axis perpendicular to the baseline), so `'ok'` means no evidence of movement. A solve costs about a second per camera on a loaded machine (single-threaded BLAS is much faster; set `OMP_NUM_THREADS=1` in a worker process), so run `update` in a worker thread.

## Status: pane (2026-05, hand-pose-research)

`interface/calibpane.py` is the calibration and fusion view as an app pane: `CalibPane.draw(pg, surf, rect, font, posterior3d=None)` draws into a rect with no event loop, on top of the shared `calibview.draw_scene`. Content: frustums at the calibrated poses, the fused 3D skeleton (multi-view DLT; a `Posterior3D` with `.mean` and optional `.depth_sd` replaces it and adds depth bars), rays from each camera to fingertips and wrist, and per camera a tracker graph (detected nodes, residual line to the reprojection of the fused point) with verdict, uncertainty and rolling strips (reprojection, detection, nodes seen, jitter, latency). `Pairer` and `LiveFeed.pump` now pair cameras by capture stamp (nearest within 40 ms, optional clock map such as `SyncResult.to_ref`), and `kinetic-calib` reads each camera's real frame size. Verified on synthetic data only (hypothesis for real hands); `Posterior3D` is not wired until it exists.

### Multi-view 3D fusion (Cairn, 2026-12-26)

`interface/fuse3d.py`, tests in `tests/test_fuse3d.py` (5 pass, about 1.6 ms per update for 21 nodes and 3 cameras). Proposal; the 2D `JointFuser` stays as the fallback until a calibration exists.

- Latent per node: 3D position and velocity in the reference camera's frame (one global scale from `calibrate_online`). Prior: the same constant-velocity dynamics. Factor per camera with a detection: `y = proj(K (R X + t)) + e`, pixel noise `(bias² + sd²/conf)/trust`. Update: iterated Gauss-Newton with per-node backtracking (an iterated EKF); covariance is the inverse of the final information.
- `Fuser3D(n, {cam: Camera3D(pose, sd, bias, conf_min)})`, `update(t, {cam: (y_px, conf, ok)}) -> Posterior3D(mean, cov, ok, share, cams, vel, depth_sd, reproj)`, `reproj_median()`, `dominant()`, `set_pose(cam, pose)` after a re-calibration, `set_active`, `set_trust`.
- Timestamps must be on the common clock (`SyncResult.to_ref`); an offset dt shows up as about |V| dt of error. A node is triangulated on its first detections by two or more cameras, otherwise placed at `depth0` on the ray with a wide prior; a node seen by two or more cameras whose prediction is more than `gate_px` from the detections is re-triangulated.
- Synthetic findings (1.5 px noise, hand-sized point cloud 0.8 m ahead): two cameras at 0.3 m baseline beat the one-camera lift by more than 2×, three beat two; depth sd falls with baseline (0.02 m baseline more than 5× the 0.4 m one) and the small-baseline pair's reported depth sd covers its actual error; nodes that lose one camera get a larger depth sd and recover when it returns; a 3° pose error raises the median reprojection error well above the noise floor while the 3D error stays bounded.
- Caveat: a wrong pose is visible in `reproj`, not in the covariance (the model trusts the calibration). Constants (q, sd, gate) are untuned; synthetic data only.

## UI end-to-end driver (hand-pose-research)

`interface/uidriver.py` runs the real entry points (start menu, camera and calibration screen, the app) in one process under SDL's dummy drivers, posts key events, steps frames, saves screenshots and dumps state (screen, menu choices, camera verdicts, HUD line, `:` replies). The capture backend is synthetic (a hand cloud in 3D seen by pinhole cameras at known poses, so calibration converges), device enumeration runs through the real V4L2 probe against an emulated `/dev/video*`, and no camera frame is read or saved. `KINETIC_REAL_CAMERAS=1` leaves the real devices in place (state only). Scenarios: `tests/test_ui_e2e.py` (`uv run pytest tests/test_ui_e2e.py`; `KINETIC_UI_SHOTS=DIR` keeps the PNGs). It reproduces the menu-C crash on the commit before the fix. Limits (measured): the single-camera path opens the real detector directly, so scenarios use two cameras; `--tui` uses the default telemetry port 7077, and the panel spawn is stubbed.

## Camera feed in the calibration view (status, 2026-12-27)

The `C` screen shows a live thumbnail per toggled camera along the bottom of the frustum scene, with the detected hand skeleton drawn on it. `V` hides or shows the feed (default on), `M` mirrors picture and landmarks together. The in-app pane has the same drawing (`CalibPane.feed_on`, `mirror`, `toggle_feed()`, off by default; frames come from `frames_fn` or the `frames=` argument of `draw`).

Privacy: a frame is a small in-memory RGB copy kept by the capture worker and only blitted to the window; it is never written, logged or sent to telemetry. The UI driver's screenshots use the synthetic backend, and with `KINETIC_REAL_CAMERAS=1` it blanks every feed rect (`calibview.FEED_RECTS`) before saving. Status: confirmed on synthetic frames only (`tests/test_ui_e2e.py::test_e_feed_thumbnails…`); not yet looked at on a real camera.

### Known geometry, skeleton consistency and intrinsics (Cairn, 2026-12-27)

Proposal; synthetic data only. Code in `interface/calibrate_online.py`, `fuse3d.py`, `intrinsics.py`; tests in `tests/test_calibrate_online.py`, `test_fuse3d.py`, `test_intrinsics.py`.

- **Entered geometry as a check.** `set_known_baseline(cam, metres, direction=None)` and `set_known_pose(cam, pose)` fix the metric scale; `ground_truth_check()` returns per camera direction and rotation error (degrees, scale-free, always independent) and a relative baseline-length error, which is only reported when the scale comes from elsewhere (known bones, or another camera's entry; otherwise it is fixed to the entry and `None`). The estimate is kept apart from the entered pose, so the check does not feed back. A wrongly entered direction shows as an error above 20° in the test.
- **The hand as an articulated target.** `set_bones(edges, known={(a, b): metres})` adds bone lengths as parameters shared by all frames in the bundle adjustment (soft residual, `bone_px` per relative error), with optional known lengths that fix the scale. `bone_report()` gives each bone's estimated length, its spread over frames and n, plus the median reprojection error per node (landmark noise). `OnlineCalibrator.bone_stats(edges)` and `Fuser3D.bone_stats(edges)` give mean, sd and cv of triangulated bone length over time; a 0.3 rad pose error raised the mean cv from about 3% to above 1.5× that (a pitch error is partly absorbed, so the effect is modest for small errors). Not done: view-dependent per-node bias, and a bone-length factor inside the `Fuser3D` filter (it would couple nodes).
- **Intrinsics.** V4L2 gives the resolution, not the focal length. `intrinsics.guess_intrinsics(label, w, h)` uses a spec table (only the C930e is a datasheet value; the Trust and the integrated camera are flagged `assumed: not verified`) and otherwise a blanket 60° guess, with a source string. `calibrate_intrinsics(corner_views, board, size)` is Zhang's method with radial k1, k2; saved per device under `data/calibration/intrinsics/` (corners only, no frames), `OnlineCalibrator.use_device_intrinsics(i)` prefers it. `OnlineCalibrator(refine_focal=True)` refines each focal in the bundle adjustment with a prior (sd 0.2 in log f) and reports `focal_px`, `focal_sd_px`, `focal_weak` in `state()`. Synthetic: a 75° guess (417 px) for a 60° camera (554 px) converged to within 1% with sd about 5 px.
- **Hand against checkerboard.** Both feed `camgeom.calibrate`/`OnlineCalibrator` and return the same `Calibration`; the board path was tested with corner frames and a board-square scale. The real-camera comparison is not yet run.
- `Fuser3D.cov_trace()` returns times and per-node covariance traces, `trajectory()` the posterior means, `unproject(cam, px)` rays in the reference frame (`fuse3d.unproject` for a bare pose).

## Visual proof of the calibration (status, 2026-12-27)

`interface/calibproof.py`, drawn by the `C` screen and the in-app pane (`CalibPane.proof`, `sel.proof_on`). Keys on the `C` screen: `T` proof panel, `U` cycles the view (projection, unprojection, both), `B` enters the ground-truth baseline (`camera metres [deg]`, e.g. `2 0.06 0`), `K` checkerboard intrinsics (stub: reports not implemented).

- **Unprojection:** rays from each camera centre through its observed landmarks, the triangulated points, and a red line from every ray to its point (the miss); the panel gives the mean miss per camera in scene units. Confirmed on synthetic data: exact observations give 1e-9, a 3 px error gives about 3 px × depth / f.
- **Uncertainty:** covariance ellipsoids (2 sigma) on the wrist and fingertips and a depth-sd timeline with the first value next to the current one. Hypothesis: the covariance comes from 1 px detection noise through the projection Jacobian (`triangulation_cov`), not from `Fuser3D`; it excludes calibration error, and the panel says so.
- **Ground truth:** entered vs estimated baseline length and direction (angle from the reference camera's x axis). Without a metric scale the estimate is in scene units and the panel shows the scale needed; colour sage under 10 %, amber under 25 %, clay above (thresholds are hypotheses). Cairn's constraint and `bone_stats()` are not consumed yet.
- **Bones:** per-bone length cv (sd/mean) over the settled frames; optional known hand length (`BoneStats(known_hand_length=...)`) sets the scale.
- **K source:** per camera, from the calibrator state.

Status: confirmed on synthetic data only (`tests/test_calibproof.py`, `test_ui_e2e.py::test_f_proof…`); not tried on real cameras. A bug found by the unit test with a turned camera (R instead of R^T for rays) is fixed.

## Clap sync on the C screen (status, 2026-12-27)

`calibsync.py` holds the per-camera delay (`Delays`: clock offset from the clap plus how far the picture trails the sound). `LiveFeed` applies it as `to_ref` when pairing frames, so a slow camera's frame is matched to the instant it shows, not the instant it was read. On `C`: `Z` starts a clap sync over the toggled cameras (clap three times; `syncrun.SyncRun`, audio in memory only), the screen shows `timing: <tag> ±N ms` and the paired gap, and `S` writes the delays next to the calibration (`<name>.sync`), `Y` reads them back.

Status: **synthetic only.** Tests use a stub for the audio side and cameras with a built-in 0.12 s lag; pairing by corrected stamps cuts the paired-content error from 0.12 s to under 0.03 s (the rest is frame quantisation). Not yet checked with a real clap on the real cameras. Screenshots could not be viewed in this session, so the layout of the timing line is unverified by eye.

Finding (hypothesis): the IR "agree / disagree" flip is the calibrator's honest early reading, not lag. In the synthetic run, at 16-24 frames the hand points are nearly planar (3D ratio 0.15), the essential matrix is poorly determined and rotation sd is 18 deg; from about 32-60 frames it settles (rotation sd 0.05-0.3 deg). Suggestion: show "calibrating" until a minimum frame count or the planarity check passes. Not yet checked against real lag.

Open: K checkerboard capture, and the proof panel overlapping the tracker columns in a small pane.

## C-screen flow with the pose graph only (status, 2026-12-27)

No checkerboard: the `K` key is no longer advertised in the footer (the stub stays, unadvertised). Driver scenario `test_h`: toggle RGB and IR, `Z` sync (audio stubbed, IR given 0.12 s lag), both cameras reach agree, `S` writes the calibration and its `.sync`, `N` then `Y` loads it back with the same delays. **Synthetic only.**

Found in the driver: the third synthetic camera (0.6 m off, turned 20 deg) stays "calibrating" for 900+ frames (reproj 17.7 px falling to 9.7 px at n=60, with or without lag or sync), while the nearer IR camera agrees in about 60 frames. A hypothesis for the real setup: a wide baseline plus a large turn converges slowly with hand points only. Not tested with real cameras.

Update (2026-12-27, from Plumb's review): the "third camera stalls" finding above was a driver bug, not wide-baseline convergence: the synthetic cameras projected at 60 deg HFOV while the calibrator assumed the table value for the device name. The driver now uses `guess_intrinsics(name)` for both, and all three synthetic cameras reach agree in `test_h`. Also fixed: the timing line wraps to the panel width, landmarks are clipped to their thumbnail, and setting a baseline (`B`) resets the proof panel's bone and uncertainty history, which was in the old unit. Synthetic only.
