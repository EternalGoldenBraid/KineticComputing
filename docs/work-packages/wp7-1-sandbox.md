---
parent: research/kinetic-interface
nav: "7.1 Sandbox"
status: done
owner: kinetic-dev
issue: 5
date: 2026-12-22
---

# WP7.1: Interactive sandbox

Issue [#5](https://github.com/EternalGoldenBraid/KineticComputing/issues/5). Sphere in a cube with force input; stable physics and readable feedback.

**Status: done (milestone 1).** `interface/physics.py`, `interface/sandbox.py`, tests in `tests/test_sandbox.py`. Part of [WP7](/research/kinetic-interface); the sandbox is still the host of the current interface.

## Notes (milestone 1)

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

## Formulation notes (proposal, from the original WP7 page)

A scalar potential U_θ(r | z_t) induces F(r, t) = −∇ᵣU. The object follows m r″ = F − γ r′ in the cube [−1, 1]³, semi-implicit Euler at a fixed step, wall restitution, reset.

- Uniform force (linear potential U = −u·r) and a quadratic well U = k/2 |r − c|² are in `physics.py`.
- A directly parameterised vector field is the alternative if non-conservative control is needed; the flux substrate ([7.13](/work-packages/wp7-13-body-flux-force)) is such a field.
- Force, velocity and position are different control orders; the sandbox is built so the input can be any of them.
- Pose coordinates are body-relative and normalised, with confidence, timestamps and missing observations tracked.
