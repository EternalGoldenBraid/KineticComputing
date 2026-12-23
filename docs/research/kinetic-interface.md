---
nav: "WP7 Kinetic interface"
parent: work-packages
status: active
group-by: status
---

# WP7: Kinetic interface (root work package)

**Status: proposal.** Source: [issue #4](https://github.com/EternalGoldenBraid/KineticComputing/issues/4) (Nicklas, Aino). Nothing here is an accepted decision.

## Goal

A closed loop, and the thing we want to learn about is the interpretation step:

body → pose graph/history → latent state z(t) → pose-conditioned volumetric field → virtual object → visual feedback → human adaptation.

Pose comes from an existing estimator (MediaPipe or comparable). We do not build a tracker, and we do not make the mocap/IMU model more complex for this. IMU fusion stays an optional parallel improvement; neural sensors could later constrain the same z(t). Page semantics (click as depth, zoom, navigation) are **not** hardcoded: first a sphere in a cube.

<DocGraph src="/graph/kinetic-interface/overview.json" height="380px" />

## Candidate formulation (proposal)

A scalar potential U_θ(r | z_t) induces F(r, t) = −∇ᵣU. The object follows

m r″ = F − γ r′   in the cube [−1, 1]³, semi-implicit Euler at a fixed step, wall restitution, reset.

- Baseline: uniform force (linear potential U = −u·r). Next: spatially varying fields, e.g. a quadratic well U = k/2 |r − c|².
- A directly parameterised vector field is the alternative if non-conservative control turns out to be needed.
- Force, velocity and position are different control orders; the sandbox is built so the input can be any of them later.
- Pose coordinates are body-relative and normalised, with confidence, timestamps and missing observations tracked.

## Child experiments

| ID | Experiment | Depends on | Hypothesis / observable | Page (status lives there) |
| --- | --- | --- | --- | --- |
| 7.1 (#5) | Interactive sandbox | none | Physics is stable and the feedback is readable. Observable: tests, rendered views, per-trial log. | [7.1](/work-packages/wp7-1-sandbox) |
| 7.2 (#6) | Pose frontend, replayable log | none | A replayed pose log gives the same view as the webcam. Observable: latency, missing-data rate. | [7.2](/work-packages/wp7-2-pose-frontend) |
| 7.3 (#7) | Pose-to-field baseline | 7.1, 7.2 | A transparent mapping (dead zone, damping, calibration) makes the sphere controllable. Observable: latency, stability, target acquisition. | [7.3](/work-packages/wp7-3-pose-to-force) |
| 7.4 (#8) | Personalised learning | 7.3, Nicklas | History/dynamics predict the cue better than static pose on held-out trials. Observable: directional error, acquisition time, overshoot, unintended movement, uncertainty. | [7.4](/work-packages/wp7-4-personalised-learning) |
| 7.5 (#9) | Later | 7.4 | Spatial fields, IMU/neural modalities, navigation semantics. | [7.5](/work-packages/wp7-5-later) |
| 7.6 (#11) | Hand-pose model survey and benchmark | 7.7 | Some hand model gives usable, low-latency keypoints at close range on a laptop and on an embedded GPU board. Observable: fps, latency, missing rate, z usefulness. | [7.6](/work-packages/wp7-6-hand-pose-benchmark) |
| 7.7 (#12) | Adaptive keypoint subgraph | 7.3 | Control quality degrades gracefully as the interpreted subgraph shrinks (full body, upper body, hand and torso, hand). Observable: acquisition time, overshoot, latency and compute vs node count. | [7.7](/work-packages/wp7-7-adaptive-subgraph) |
| 7.8 (#13) | UX test bench: dev panel, virtual avatar | 7.3 | A developer panel and a virtual avatar make the pose-to-force mapping inspectable without a camera. Observable: calibration/neutral/dead-zone shown live; headless avatar runs. | [7.8](/work-packages/wp7-8-ux-testbench) |
| 7.9 (#14) | Wrist fusion fallback | 7.3, 7.6 | With the hand out of view, a one-node camera+IMU model keeps wrist error and force continuity better than hold-last or decay for a bounded time. Observable: error and force continuity vs time since loss. | [7.9](/work-packages/wp7-9-wrist-fusion-fallback) |
| 7.10 (#15) | Whole-body conditioning | 7.3, 7.7 | Conditioning on the whole body predicts intended direction earlier or more accurately than the wrist alone. Observable: time to correct direction and accuracy, wrist-only vs all joints. | [7.10](/work-packages/wp7-10-whole-body-conditioning) |
| 7.11 (#16) | Pose-parametrised force field | 7.3, 7.8 | Attractor placement by the hand, then a whole-body potential landscape, reaches cues faster and feels more controllable than the push mapping. | [7.11](/work-packages/wp7-11-pose-force-field) |
| 7.12 (#17) | IMU wearables | 7.9 | Scope a wristband and glove as extra observations; test raw-IMU rate, latency and drift. | [7.12](/work-packages/wp7-12-imu-wearables) |
| 7.13 (#18) | Whole-body motion-flux force | 7.3, 7.7 | The mean velocity of all tracked nodes, integrated into a decaying momentum substrate, gives an intuitive lift-like control with no labels. Observable: sphere height vs hand height, lift decay time. | [7.13](/work-packages/wp7-13-body-flux-force) |
| 7.14 (#19) | Face mode | 7.11, 7.13 | Head pose and face keypoints parametrise the control volume. Observable: time to cue and controllability vs hand; head-pose jitter at rest. | [7.14](/work-packages/wp7-14-face-mode) |

The vision constraint holds throughout: the computer presents the directional cue, the human invents the movement ([vision](/vision)). Learned intent is never claimed from synthetic data.

## Milestone 1: sandbox (7.1)

Run it: `uv run python -m kineticcomputing.interface.sandbox` (window; arrows = x/y force, Q/E = depth, R = new cue). Headless, with a synthetic autopilot: `uv run python -m kineticcomputing.interface.sandbox --headless --out data/sandbox`. Tests: `uv run pytest tests/test_sandbox.py`.

- Code: `src/kineticcomputing/interface/physics.py` (sphere, fields, trial metrics), `sandbox.py` (viewer and input sources). The physics does not import the viewer.
- The viewer shows the cube, depth cues (floor shadow and grid, size), the cue ring, the trail, the force arrow and, for non-uniform fields, a field slice at z = 0.
- Each trial logs success, time to acquire, path efficiency and final distance to `trials.json`.
- Screenshots below are exports of the headless run (synthetic input, seed 0, t = 0.7 s).

![Uniform field](/kinetic-interface/sandbox-uniform.png)

![Well field with slice arrows](/kinetic-interface/sandbox-well.png)

### Limits

- The interactive window with real keyboard input was not exercised by the agent (no display session); the headless path renders the same code.
- The synthetic autopilot (PD control toward the cue) is a test fixture, not a model of a human.
- With the well field the autopilot does not acquire cues within 3 s: the well pulls it back toward the centre. A property of this fixture, not a finding.
- No OS mouse events, no camera, no learning.
- Rendering is a hand-written pygame projection, adequate for 7.1; a different renderer may be needed later.

## Pose frontend (7.2, [#6](https://github.com/EternalGoldenBraid/KineticComputing/issues/6))

Laptop webcam → MediaPipe Pose Landmarker (lite, 33 landmarks, world coordinates in metres) → timestamped pose log → live view. A replayer re-emits a log on its recorded clock into the same view, so everything downstream can be tested without a camera or a person.

- Code: `src/kineticcomputing/interface/pose.py` (log format, normalisation, replay, summary; no camera imports) and `capture.py` (camera, estimator, view). The camera libraries are an optional dependency group: `uv run --group camera ...`.
- Live: `uv run --group camera python -m kineticcomputing.interface.capture --seconds 15 --out data/poses/run1.jsonl`. Replay: `... capture --replay data/poses/run1.jsonl`. The model file goes in `data/models/` (URL in the module docstring).
- Privacy: camera frames are shown on screen only. The log holds landmark coordinates, visibility and latency, never images; `data/` is gitignored.
- Missing data: a frame without a detection is logged with `lm: null` and kept as a gap, not interpolated.
- Normalised pose: origin at the shoulder midpoint, unit = shoulder width, y up, z toward the camera. The shoulders rather than the hips because a laptop camera does not see the hips: in the first live runs hip visibility was about 0 while the shoulders were at 1.0. Missing when either shoulder has visibility below 0.5.

First live measurements (one person, one laptop camera 0, one session, upper body in view):

| Run | Frames | fps | Missing | Latency p50 / p95 |
| --- | --- | --- | --- | --- |
| 1 (8 s) | 135 | 17.6 | 9.6 % | 14 / 21 ms |
| 2 (10 s) | 118 | 12.5 | 0 % | 15 / 20 ms |

Latency here is estimator time per frame (capture to landmarks), not end-to-end camera-to-display. The frame rate is capped by the camera, the estimator and the on-screen view together and varied between runs; it was not tuned. Run 1 started before the user was in view, which is where its gaps come from. Two runs are an anecdote, not a benchmark.

![Replay view, synthetic log](/kinetic-interface/pose-replay-synthetic.png)

The image is the view driven by a synthetic log (a made-up figure), not a recording of a person.

### Limits

- The estimator is used as is; nothing here evaluates its accuracy.
- Wrist visibility varied between runs (one wrist about 0.1 in run 2), so any later mapping should use confidence.
- Synthetic-log tests cover the format, normalisation invariance, gaps and replay order (4 tests); the live path has no automated test.
- The log carries no camera calibration, so depth (z) is the estimator's own scale.

## Pose-to-force baseline (7.3, [#7](https://github.com/EternalGoldenBraid/KineticComputing/issues/7))

Deliberately simple, no learning. The right wrist, relative to a neutral position calibrated from the first 20 valid frames (hold still), gives a force per axis: zero inside a dead zone of 0.25 shoulder widths, then linear to saturation at 1.0 shoulder width, smoothed with a 0.08 s time constant. Missing pose lets the force decay to zero; nothing is extrapolated. Hand up gives +y, image-right gives +x, toward the camera gives +z (the sandbox mirrors x by default, like a mirror view; `--no-mirror` turns it off; `PoseToForce` itself defaults to unmirrored).

- Code: `pose_control.py` (mapper, replay and live inputs, scripted test motion), wired into the sandbox: `--pose-live` (webcam), `--pose-replay scripted|<log>`.
- Verification: a scripted motion (rest, hand up, hand right, hand toward the camera, each held 1 s and returned) is replayed through the mapper into the sphere. Each segment must move the sphere along the matching axis by at least 0.15 cube units with the other axes below 20 % of that. 3 tests, including dead-zone rest and decay on missing pose.
- Headless: `uv run python -m kineticcomputing.interface.sandbox --headless --pose-replay scripted --seconds 10`.

![Scripted hand-up segment](/kinetic-interface/pose-scripted-up.png)

Force arrow (red) points up while the scripted hand is raised, and the sphere rises.

### Camera overlay view

With `--pose-live` the window opens in an overlay view (`V` toggles to the free 3D view): the dimmed camera image is the plane z = 0 of the volume, the sphere, target and cube are drawn by a pinhole at the physical camera (`OverlayCamera`), so x/y line up with the image, and z toward the camera makes things larger. A red ring marks the tracked wrist. The image is flipped (mirror is the default) so the picture and the force agree. Camera pixels stay in memory only and are never saved or logged. Checked headless with a synthetic backdrop (not a real camera frame).

### Limits

- The overlay depth scale (camera 3 units from the plane, cube half-side = 42 % of window height) is an arbitrary choice, not calibrated to the real camera.
- The scripted motion is synthetic, so it tests the mapping, not the estimator or a person. It does not test the sign of x on a live camera; that needs a person (`--no-mirror` exists for that reason).
- No real video of a defined motion has been used yet. A bounded Wikimedia Commons search found no clearly suitable clip (hits were push-up and sign-language videos, which do not map cleanly onto three axes).
- No latency, stability or target-acquisition measurements with a human yet, which are the observables for this experiment.
- Sphere has no spring: it stops when the force is zero, it does not return.
