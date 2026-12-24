---
parent: research/kinetic-interface
nav: "7.4 Personalised learning"
status: parked
owner: Nicklas, kinetic-dev
issue: 8
date: 2026-12-22
---

# WP7.4: Personalised learning

**Parked: see branch `archive/wp7-4-cue-adaptation`.** The cue-conditioned substrate adaptation was judged premature; the work continues as [WP7.18](/work-packages/wp7-18-predictive-wind-dialogue). The app keeps the cue, trial loop, logger and replay, and the substrate parameters stay fixed.

Issue [#8](https://github.com/EternalGoldenBraid/KineticComputing/issues/8). Pose history and dynamics should predict the cue better than static pose on held-out trials.

**Status: proposed.** Needs a human in the loop and the current [whole-body flux baseline (WP7.13)](/work-packages/wp7-13-body-flux-force) measured first, per [decision 0004](/decisions/0004-flux-baseline).

## Proposed research sequence

Two linked subpages of WP7.4 (same issue #8; no new work packages):

1. [Adaptive sphere control](/work-packages/wp7-4-adaptive-sphere-control): learn a personalised motion-to-control mapping while the user learns to reach cues.
2. [Adaptive kinetic typing](/work-packages/wp7-4-adaptive-kinetic-typing): extend the adaptive interface to discrete, symbolic communication using prompted phrases.

Both proposals are from Nicklas's 2026-12-23 discussion. Keep the sensing, control mapping, and effector separate; neither proposal commits to a particular inference or learning algorithm.

## Potential future research collaboration / doctoral supervision

**Antti Oulasvirta (Aalto University)** — bookmarked by Nicklas on 2026-12-23 as a potential doctoral supervisor or research collaborator, not a confirmed supervision arrangement.

- Specific overlap: information-theoretic measurement of full-body movement, computational user-interface design and adaptation, and multimodal input.
- [Information Capacity of Full-Body Movements (Oulasvirta, Roos, Modig & Leppänen, CHI 2013)](https://doi.org/10.1145/2470654.2466169): estimates movement information capacity via mutual information of repeated trajectories, accounting for movement complexity and reproducibility.
- [Aalto HCI research group](https://www.aalto.fi/en/department-of-information-and-communications-engineering/human-computer-interaction) — professional contact: antti.oulasvirta@aalto.fi.
- Possible conversation: whether the adaptive sphere and kinetic typing experiments, and later the AudioViz/dance integration, could develop into doctoral or equivalent research.

Supervision availability and programme eligibility have not been established. No outreach yet.
