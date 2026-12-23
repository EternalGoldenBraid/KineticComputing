---
parent: research/kinetic-interface
nav: "7.9 Wrist fusion fallback"
status: proposed
owner: unassigned
issue: 14
date: 2026-12-22
---

# WP7.9: Wrist fusion fallback (camera plus IMU)

Issue [#14](https://github.com/EternalGoldenBraid/KineticComputing/issues/14). Proposal from Nicklas, 2026-12-22.

**Problem.** When the hand leaves the camera view, the pose-to-force path loses everything. Only one node is then observable: the wrist, which is what a single wrist-worn IMU measures.

**Proposal.** A one-node (wrist) state-space model that takes the camera wrist position as an external observation when it is visible and IMU acceleration always, so the estimate degrades gracefully instead of dropping to zero force. The camera side stays a thin wrapper over whatever pose or hand model is in use (MediaPipe today). It reuses the existing factor-graph and MAP code (`model.py`, `inference.py`) rather than adding inference machinery.

**Hypothesis (not tested).** During camera loss, wrist position error and force discontinuity grow more slowly with fusion than with hold-last or decay baselines, for a bounded loss time.

**Observable.** Wrist position error and force continuity versus time since camera loss.

**Scope limits.**
- Simulated IMU first, as in the [mocap fusion experiment](/experiments/2026-12-21-mocap-fusion); real IMU later.
- IMU drift is expected to dominate after a few seconds. The page will say how long the fallback is usable, not that it replaces the camera.
- **Re-scope needed.** The problem statement assumes the wrist mapper, which was discarded for the flux baseline ([decision 0004](/decisions/0004-flux-baseline)). Under flux the question becomes which nodes an IMU could stand in for; not scoped.
- Depends on a wrist-state model and on a model from [7.6](/work-packages/wp7-6-hand-pose-benchmark) for the camera side. Not started.
