---
parent: research/kinetic-interface
nav: "7.25 Camera calibration debug view"
status: proposed
owner: Plumb (calibration owner); Cairn (geometry), Vernier (view, checks), Moss (app); Helm (WP7 lead)
date: 2026-12-27
---

# WP7.25: Camera calibration debug view (build log)

Current-state build log and module inventory for the multi-camera calibration pipeline. Design, decisions, acceptance criteria and the live-test script live on [WP7.26](/work-packages/wp7-26-camera-calibration).

**Verification status:** everything below is verified on **synthetic data only**. No real two-camera, microphone, or clap run has been performed yet.

## Module inventory

| Module | Role | Tests | State |
|---|---|---|---|
| `interface/camgeom.py` | Pinhole `K`, `CameraPose`, RANSAC 8-point essential matrix, cheirality, DLT triangulation, bootstrap uncertainty, degeneracy checks | `tests/test_camgeom.py` | built, synthetic only |
| `interface/intrinsics.py` | Spec-FOV table (`C930e` datasheet; `Trust` and `Integrated Camera` assumed), Zhang checkerboard calibration + radial `k1, k2`, per-device JSON | `tests/test_intrinsics.py` | built, synthetic only |
| `interface/calibrate_online.py` | `OnlineCalibrator`: bounded diverse frame window, N-camera pairwise solve + scale unification + sparse BA, shared bone lengths, optional focal refinement, known-baseline check (immediate rescale), JSON save/load (including `known` and `bones`), epipolar drift check | `tests/test_calibrate_online.py` | built, synthetic only |
| `interface/fuse3d.py` | `Fuser3D`: iterated EKF over 3D node position + velocity with per-camera projection factors, `unproject`, `bone_stats`, `cov_trace` | `tests/test_fuse3d.py` | built, synthetic only |
| `interface/calibview.py` | `C` screen (`run_camera_select`): 3D frustum scene, grid/sphere layout (`L`), live clipped thumbnails (`V` toggle, `M` mirror), `CairnCalibrator` adapter, save/load (`S`/`Y`/`N`), clap sync (`Z`), wrapped `timing:` line, reason lines under calibrating/disagreeing cameras | `tests/test_ui_e2e.py` | built, synthetic only |
| `interface/calibproof.py` | Visual proof panel (`T`), view cycling (`U`: projection / unprojection / both), back-projected rays + miss lines, covariance ellipsoids + depth-sd timeline, entered vs estimated baseline (`B`), bone-length CV strip, `K` source | `tests/test_calibproof.py`, `tests/test_ui_e2e.py` | built, synthetic only |
| `interface/calibsync.py` | `Delays` (clock offset + AV picture lag), applied as `to_ref` in `LiveFeed` and `Fuser3D`, saved/loaded as `<name>.sync` | `tests/test_calibsync.py`, `tests/test_ui_e2e.py` | built, synthetic only |
| `interface/calibpane.py` | In-app calibration & fusion pane (`:calib` / `Y`, `[` proof, `]` view, clipped tracker columns) | `tests/test_ui_e2e_views.py` | built, synthetic only |
| `interface/uidriver.py` | Headless SDL UI end-to-end driver (`GeoWorker` synthetic 3D hand using `guess_intrinsics` + emulated V4L2 probe; `KINETIC_REAL_CAMERAS=1` keeps real devices and blanks `FEED_RECTS`) | `tests/test_ui_e2e.py` | built, synthetic only |
| `interface/calib_check.py`, `calibrun.py` | Legacy 2D planar RGB/IR check (`fuse_bench` protocol) | `tests/test_fuse_bench.py` | built, superseded by 3D calibration |

## Current calibration flow (C screen -> app)

1. `uv run kinetic` -> press `C` to open camera selection and calibration.
2. Press `1`-`9` to toggle cameras; the first enabled camera is the reference frame. Live thumbnails draw at the bottom (`V` hides, `M` mirrors).
3. Press `Z` to run clap sync (`syncrun.SyncRun`); offsets and picture lag are applied when pairing frames (`LiveFeed` nearest within 40 ms) and saved alongside the calibration as `<name>.sync`.
4. As the hand moves, `OnlineCalibrator` solves each camera against the reference and refines all poses jointly by sparse bundle adjustment. A camera stays `calibrating` (with reason lines shown under its row) until `n_frames >= 25`, points are non-planar (`planarity >= 0.02`, `conditioning >= 3e-3`), `parallax >= 2 deg`, and bootstrap `rotation_sd <= 2 deg`.
5. Press `T` for the proof panel, `U` to cycle projection / unprojection / both, `B` to enter a known baseline (`camera metres [deg]`).
6. Press `S` to save (`data/calibration/calib-*.json` + `.sync`), `Y` to load, `N` to start fresh.
7. Run `uv run kinetic --calibration FILE --camera a,b` to load `FILE` and `FILE.sync` into `Fuser3D` (HUD shows `fusion: 3D (calibrated)`, falling back to 2D on fuser error).

## Synthetic findings

- **Three-camera convergence (`test_h`, `03e8518`):** all three synthetic cameras (`0:RGB`, `2:IR`, `4:RGB` Logitech C930e at `0.6 m`, `20 deg`) reach `agree` after clap sync (`2:IR` ~0.9 px, `4:RGB` ~0.1 px), save `.json` + `.sync`, and reload cleanly. Screenshots inspected by eye (`00-flow_calibrating.png`, `01-flow_agree.png`): reason lines, wrapped `timing:` line, and clipped thumbnail skeletons all render cleanly.
- **Proof panel after baseline entry (`test_f`, `db3c34e`):** inspected by eye (`00-proof_both.png`, `01-proof_unprojection.png`). Immediate pose rescaling on `B` + proof history reset yields bone-length median CV `0.01` (sage green) with no scale-jump artefact in `depth sd`.
- **Root cause of the earlier third-camera stall (2026-12-27, Plumb):** the earlier stall (`calibrating` for 900+ frames) was a driver intrinsics mismatch (`uidriver.pose_for` projected at 60 deg HFOV while `use_device_intrinsics` assigned C930e 90 deg diagonal), not slow wide-baseline convergence. Fixed in `03e8518`. Real-camera lesson: an off FOV guess stalls calibration unless `refine_focal=True` is enabled or the FOV is verified.
- **3D fusion (`fuse3d.py`):** ~1.6 ms per update for 21 nodes and 3 cameras; 0.3 m baseline beats single-camera lift by >2x; small-baseline depth sd scales honestly (>5x larger at 0.02 m vs 0.4 m); a 3 deg pose error raises median reprojection error well above the noise floor while covariance remains blind to calibration error.
- **Clap sync (`calibsync.py`):** with a 0.12 s synthetic pipeline lag and stubbed audio, corrected timestamps cut paired-content error from 0.12 s to <0.03 s (frame quantisation floor).

## Open items (2026-12-27)

1. **`CairnCalibrator` default wiring:** wire `set_bones(HAND21.edges)` and `refine_focal=True` for unverified/assumed-FOV cameras, surfacing `focal_weak` in the UI (Plumb).
2. **First real two-camera live test:** run the protocol on [WP7.26](/work-packages/wp7-26-camera-calibration#first-live-test-for-nicklas) with two separate webcams and real claps.

Recently resolved (2026-12-27): `a293b20` (Cairn: deduplicated verdict reasons, persisted `known` baselines/poses and `bones` in calibration JSON); `03e8518` (Vernier: matched `uidriver` intrinsics, 3-camera `test_h`, wrapped `timing:` line, clipped thumbnail landmarks, reset proof history on `B`); `db3c34e` (Cairn: immediate `_apply_known()` on `set_known_baseline`/`set_known_pose`).

## Privacy contract

Live camera frames exist only as small in-memory RGB copies for on-screen thumbnail blitting; they are never written to disk, logged, or sent over telemetry. Calibration JSON, `.sync`, and intrinsics files store numbers only. UI driver tests use synthetic capture by default, and with `KINETIC_REAL_CAMERAS=1` every rect in `calibview.FEED_RECTS` is blanked before saving any screenshot.

## Reprojection-error plot (status, 2026-12-27)

`calibproof.ReprojPlot`: one line per camera, mean landmark-to-reprojection distance in px, a fixed 30 s window (bounded in time and in samples), y axis to a 1-2-5 ceiling, x axis "seconds ago", legend with the latest value per camera. It sits in the proof panel (`T`) on the `C` screen and in the in-app pane's proof panel (it is skipped when less than about 200 px remain below the depth line, so the bone bars keep their room). It is a consistency measure between cameras, not accuracy against ground truth. Synthetic only; the plot was checked by pixel tests (nothing drawn outside its rect, each camera's colour present, lower error plots lower), not by eye. Open: in-app pane wiring with Moss, and a taller pane so it fits.

## WP7.26b status: background features on the C screen (Vernier, 2026-05-23)

Status: **finding, synthetic only**. Each non-reference row on the `C` screen now shows the background-feature state under the calibrator reasons: `bg: N matches (X % inliers), used`, or `bg: hand only - <reasons>`.

Driver scenario `test_k` (`tests/test_ui_e2e.py`), through the real entry point with textured synthetic room frames (three depth layers):

- No hand: the RGB camera calibrates from background matches alone (311 inliers, 99 %, verdict agree).
- Blank wall: falls back cleanly ("too few background features (blank wall?)"), hand used.
- A single flat textured wall is refused by the calibrator ("little parallax", "points nearly planar"), so a real room needs depth.
- IR cameras are grey, have no background features and need the hand.

Inspection: the screenshots were checked by a pixel-exact match of the rendered line in the expected colour (no image viewer); an eye check is left to a reviewer.
