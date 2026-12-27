---
nav: "WP7 Kinetic interface"
parent: work-packages
status: active
group-by: status
---

# WP7: Kinetic interface (root work package)

**Status: active.** Source: [issue #4](https://github.com/EternalGoldenBraid/KineticComputing/issues/4) (Nicklas, Aino). Control baseline: whole-body flux, accepted by Nicklas on 2026-12-23 ([decision 0004](/decisions/0004-flux-baseline)); everything about flux is hypothesis-level.

## What the interface is

A closed loop in which the interpretation step is the object of study:

body → tracked nodes (pose or hand) → node velocities → spatial flux substrate → sphere → visual feedback → human adaptation.

Pose comes from an existing estimator (MediaPipe pose or hand); we do not build a tracker. Page semantics (click, zoom, navigation) are not hardcoded: the task is a sphere in a cube with a target cue.

<DocGraph src="/graph/kinetic-interface/overview.json" height="380px" />

### Control: whole-body flux ([7.13](/work-packages/wp7-13-body-flux-force))

Each visible node `i` has a normalised position (shoulder-width units, origin at the shoulder midpoint, y up) and a One-Euro-filtered velocity `v_i`. A 12³ vector grid over the cube, the force field `F`, takes momentum from each node at its position along `v_i` through a fixed Gaussian kernel and obeys the damped wave law `inertia F″ + damping F′ + restoring_pull F = wave_speed² ∇²F + push_gain · drive`, with a little `smoothing`. After a dead zone (`rest_deadband`) and saturation, the sphere obeys

m r″ = F(r) − γ r′,   F(r) = trilinear sample of F at r,   cube [−1, 1]³.

A still body gives no force; a fast motion leaves momentum that fades with `damping` and `restoring_pull`. Flux is not curl-free, so there is no potential. Node weights are equal; `inject` (0.15) and the node-to-cube scale are fixed and unverified.

### Running it

- Start menu: `uv run kinetic-sandbox` with no arguments (presets, `j/k`, Enter; `h/l` selects the camera device, listed by name with a live thumbnail that stays on screen only).
- Presets: `--preset hand|pose|avatar|replay`; explicit flags override a preset. `avatar` needs no camera (virtual body; `W`/`S` raise and lower both arms, `X` simulates lost tracking). `replay` plays the built-in scripted motion or a `pose-log-v1` log.
- Headless with synthetic input: `uv run python -m kineticcomputing.interface.sandbox --headless --pose-replay scripted --seconds 10`; `--avatar-script "lift:1-2,lower:3-4"` scripts the avatar. Tests: `uv run pytest tests/test_sandbox.py tests/test_controls.py tests/test_devpanel.py`.
- Keys: `Space` reset sphere, `R` new cue, `P` pause, `C` recalibrate, `G` graph view, `V` overlay or free view, `F11` fullscreen.
- Dev panel (vim-style): `Tab` focus, `j/k` select, `h/l` and `H/L` fine and coarse, `:set <param> <value>`, `?` help. Flux parameters: `push_gain`, `inertia`, `damping`, `restoring_pull`, `wave_speed`, `rest_deadband`, `rest_filter_hz`, `filter_opening`, `smoothing`. Last-used values persist in the gitignored `data/sandbox_settings.json`.
- Views: the cube with the sphere and cue; a dense arrow slice of F at the sphere's depth coloured by |F|; an energy-density heatmap (½|F|²); a graph view of the tracked skeleton in image space, with the node velocities. An input pill names the source (pose, hand, avatar, replay), model, camera, mirror and fps.
- Privacy: camera frames are shown on screen only. Logs hold landmark coordinates, visibility and latency, never images; `data/` is gitignored.
- Code: `src/kineticcomputing/interface/` (`physics.py`, `controlmode.py`, `fluxview.py`, `devpanel.py`, `controls.py`, `launcher.py`, `pose.py`, `hand.py`, `graph.py`, `sandbox.py`). The physics does not import the viewer.

## Current status and next

- Implemented and tested on synthetic input: flux stages 1 and 2, avatar, replay, dev panel, launcher, camera selection, resizable window.
- Not verified: real camera feel, real keyboard, whole-body behaviour with a person, node weights, scale, the effect of the injection constant.
- Next: a live run with a person and the upper body in view; measurement of acquisition time against the cue under flux; the open flux questions in [open questions](/open-questions); input benchmarking in [7.6](/work-packages/wp7-6-hand-pose-benchmark) and the UX test bench in [7.8](/work-packages/wp7-8-ux-testbench).

## Work packages

Status lives on each page; the tree groups children by status. Finished packages and their findings are under Done.

| ID | Package | Hypothesis / observable | Status | Page |
| --- | --- | --- | --- | --- |
| 7.1 (#5) | Interactive sandbox | Physics is stable and the feedback is readable. Observable: tests, rendered views, per-trial log. | done | [7.1](/work-packages/wp7-1-sandbox) |
| 7.2 (#6) | Pose frontend, replayable log | A replayed pose log gives the same view as the webcam. Observable: latency, missing-data rate. | done | [7.2](/work-packages/wp7-2-pose-frontend) |
| 7.3 (#7) | Wrist pose-to-force mapper (superseded by flux) | Wrist mapping verified on a scripted motion only; kept as history. | done | [7.3](/work-packages/wp7-3-pose-to-force) |
| 7.4 (#8) | Personalised learning | History/dynamics predict the cue better than static pose on held-out trials. Observable: directional error, acquisition time, overshoot, unintended movement, uncertainty. | proposed | [7.4](/work-packages/wp7-4-personalised-learning) |
| 7.5 (#9) | Later | Spatial fields, IMU/neural modalities, navigation semantics. | queued | [7.5](/work-packages/wp7-5-later) |
| 7.6 (#11) | Hand-pose model survey and benchmark | Some hand model gives usable, low-latency keypoints at close range on a laptop and on an embedded GPU board. Observable: fps, latency, missing rate, z usefulness. | active | [7.6](/work-packages/wp7-6-hand-pose-benchmark) |
| 7.7 (#12) | Adaptive keypoint subgraph | Control quality degrades gracefully as the interpreted subgraph shrinks. Finding: node count did not change timing through the wrist mapper. | done | [7.7](/work-packages/wp7-7-adaptive-subgraph) |
| 7.8 (#13) | UX test bench: dev panel, virtual avatar | A developer panel and a virtual avatar make the control inspectable without a camera. Observable: live panel, graph view and flux views; headless avatar runs. | active | [7.8](/work-packages/wp7-8-ux-testbench) |
| 7.9 (#14) | Wrist fusion fallback | With the hand out of view, a one-node camera+IMU model keeps wrist error and force continuity better than hold-last or decay for a bounded time. Observable: error and force continuity vs time since loss. | proposed | [7.9](/work-packages/wp7-9-wrist-fusion-fallback) |
| 7.10 (#15) | Whole-body conditioning | Conditioning on the whole body predicts intended direction earlier or more accurately than the wrist alone. Observable: time to correct direction and accuracy, wrist-only vs all joints. | proposed | [7.10](/work-packages/wp7-10-whole-body-conditioning) |
| 7.11 (#16) | Pose-parametrised force field | Attractor placement by the hand (proposal), then a whole-body potential landscape, reaches cues faster and feels more controllable than flux. | proposed | [7.11](/work-packages/wp7-11-pose-force-field) |
| 7.12 (#17) | IMU wearables | Scope a wristband and glove as extra observations; test raw-IMU rate, latency and drift. | proposed | [7.12](/work-packages/wp7-12-imu-wearables) |
| 7.13 (#18) | Whole-body motion-flux force | The mean velocity of all tracked nodes, integrated into a decaying momentum substrate, gives an intuitive lift-like control with no labels. Observable: sphere height vs hand height, lift decay time. | active (baseline) | [7.13](/work-packages/wp7-13-body-flux-force) |
| 7.14 (#19) | Face mode | Head pose and face keypoints parametrise the control volume. Observable: time to cue and controllability vs hand; head-pose jitter at rest. | proposed | [7.14](/work-packages/wp7-14-face-mode) |
| 7.15 (#20) | Multi-person as native state | A fixed-capacity node tensor with a presence mask and block-diagonal adjacency lets people enter and leave with no special-case code. Observable: field behaviour on entry and exit; slot swap rate. | proposed | [7.15](/work-packages/wp7-15-multi-person-state) |
| 7.16 (#21) | Subgraph selection and presets | A mask over the full node set selects which parts (feet, partial face, hands) inject into the flux, with presets for each. Observable: only selected nodes drive the field. | proposed | [7.16](/work-packages/wp7-16-subgraph-selection) |
| 7.17 (#22) | Auto-calibration from stillness | Fitting filter cutoff and a deadband on a still window makes the idle field near zero without hand tuning. Observable: idle field energy before and after. | proposed | [7.17](/work-packages/wp7-17-calibration) |
| 7.18 (#24) | Predictive wind dialogue | Rendering a causal tPC forecast of the sphere trajectory from the wind state alone gives the human feedback on how their motion is read, and the predictor learns from subsequent observations. Observable: forecast vs coast error on held-out synthetic traces; no leakage. | active | [7.18](/work-packages/wp7-18-predictive-wind-dialogue) |
| 7.19 (#25) | Hexagonal cell substrate (2D) | A lattice of wells at hexagonal cell centres gives the sphere places to stop, so a stop-point guess becomes p(cell) over tokens. Observable: stop-cell accuracy and calibration vs coast on synthetic traces. | proposed | [7.19](/work-packages/wp7-19-hex-cell-substrate) |
| 7.20 (#26) | Local gust effector | A wind that acts near the pointer node, so the user moves with the sphere, steers better than the global flux. Observable: cell acquisition vs reach ℓ on synthetic users. | proposed | [7.20](/work-packages/wp7-20-local-gust-effector) |
| 7.21 (#27) | Fist clutch and brake | Left fist disengages the pointer (clutch), right fist brakes the sphere. Observable: overshoot at a cell and recovery without a push, on synthetic landmarks first. | proposed | [7.21](/work-packages/wp7-21-fist-clutch-brake) |
| 7.22 (#28) | Plane-transform gestures | Hand motion read as a plane transform (pan, rotation, scale) with second-order dynamics, so a swipe glides like paper; cue = ghost of the glide; gestures saved as trajectories. Observable: transform recovery and glide on synthetic swipes. | proposed | [7.22](/work-packages/wp7-22-plane-transform-gestures) |
| 7.23 | Sensing TUI and live fusion view | Separate terminal panel for camera, source and fusion state, plus a live view of the jointly estimated pose graph with camera projections. | proposed | [7.23](/work-packages/wp7-23-sensing-tui) |
| 7.24 | Clap sync and audio separation | Webcam microphones: clap sync gives all cameras one clock (offset and rate); later, direction of arrival and source separation as an extra observation. | proposed | [7.24](/work-packages/wp7-24-audio-sync) |
| 7.25 | Camera calibration debug view | A view that shows camera calibration and matching, with the cameras placed by their extrinsics; reprojection error as the check that two real cameras agree. | proposed | [7.25](/work-packages/wp7-25-calibration-debug) |
| 7.26 | Multi-camera calibration | Calibrate the cameras then fuse in 3D: the moving hand as an articulated target, up-to-scale geometry, uncertainty and accuracy evidence visible. | proposed | [7.26](/work-packages/wp7-26-camera-calibration) |

The vision constraint holds throughout: the computer presents the directional cue, the human invents the movement ([vision](/vision)). Learned intent is never claimed from synthetic data.
