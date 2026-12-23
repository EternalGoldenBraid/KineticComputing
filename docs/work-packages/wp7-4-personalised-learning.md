---
parent: research/kinetic-interface
nav: "7.4 Personalised learning"
status: proposed
owner: Nicklas, kinetic-dev
issue: 8
date: 2026-12-22
---

# WP7.4: Personalised learning

Issue [#8](https://github.com/EternalGoldenBraid/KineticComputing/issues/8). Pose history and dynamics should predict the cue better than static pose on held-out trials.

**Status: proposed.** Needs a human in the loop and the current [whole-body flux baseline (WP7.13)](/work-packages/wp7-13-body-flux-force) measured first, per [decision 0004](/decisions/0004-flux-baseline).

## Proposed research sequence

Two linked subpages of WP7.4 (same issue #8; no new work packages):

1. [Adaptive sphere control](/work-packages/wp7-4-adaptive-sphere-control): learn a personalised motion-to-control mapping while the user learns to reach cues.
2. [Adaptive kinetic typing](/work-packages/wp7-4-adaptive-kinetic-typing): extend the adaptive interface to discrete, symbolic communication using prompted phrases.

Both proposals are from Nicklas's 2026-12-23 discussion. Keep the sensing, control mapping, and effector separate; neither proposal commits to a particular inference or learning algorithm.
