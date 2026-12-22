---
parent: research/kinetic-interface
nav: "7.10 Whole-body conditioning"
status: proposed
owner: unassigned
issue: 15
date: 2026-12-22
---

# WP7.10: Whole-body conditioning for intent inference

Issue [#15](https://github.com/EternalGoldenBraid/KineticComputing/issues/15). Proposal from Nicklas, 2026-12-22.

**Idea.** When the wrist moves toward a cue, the rest of the body adjusts too. Inference of the intended direction should condition on the whole kinematic graph, not only the wrist.

**Hypothesis (untested).** Conditioning on shoulder, elbow and trunk predicts the intended direction earlier or more accurately than the wrist alone. Caveat: the coupling is person-specific, and many joint configurations reach the same wrist position.

**Step 1, no learning.** Record cue-reaching with body pose. Compare wrist-only against all-joints with a simple regression. Observable: time to correct direction, and accuracy.

**Step 2, only if step 1 helps.** Test behind a UI flag, with self-supervised per-user calibration (links to #8).

Related: [7.7 adaptive subgraph](/work-packages/wp7-7-adaptive-subgraph), [7.9 wrist fusion](/work-packages/wp7-9-wrist-fusion-fallback).
