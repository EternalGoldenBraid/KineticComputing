---
parent: research/index
nav: "WP7 Kinetic interface"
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

| ID | Experiment | Depends on | Hypothesis / observable | Status |
| --- | --- | --- | --- | --- |
| 7.1 (#5) | Interactive sandbox | none | Physics is stable and the feedback is readable. Observable: tests, rendered views, per-trial log. | milestone 1 built (this PR) |
| 7.2 (#6) | Pose frontend, replayable log | none | A replayed pose log gives the same live view as the webcam. Observable: latency, missing-data rate. | proposed |
| 7.3 (#7) | Pose-to-field baseline | 7.1, 7.2 | A transparent mapping (dead zone, damping, calibration) makes the sphere controllable. Observable: latency, stability, target acquisition. | proposed |
| 7.4 (#8) | Personalised learning | 7.3, Nicklas | History/dynamics predict the cue better than static pose on held-out trials. Observable: directional error, acquisition time, overshoot, unintended movement, uncertainty. | proposed, needs a human |
| 7.5 (#9) | Later | 7.4 | Spatial fields, IMU/neural modalities, navigation semantics. | later |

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
