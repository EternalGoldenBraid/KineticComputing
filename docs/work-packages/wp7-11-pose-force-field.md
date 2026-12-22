---
parent: research/kinetic-interface
nav: "7.11 Pose-parametrised force field"
status: proposed
owner: unassigned
issue: 16
date: 2026-12-22
---

# WP7.11: Pose-parametrised force field

Issue [#16](https://github.com/EternalGoldenBraid/KineticComputing/issues/16). Proposal from Nicklas, 2026-12-22.

**Problem.** Today the wrist offset sets the sphere's *acceleration* (push). The sphere does not go where the hand is, which is hard to feel.

**Direction.** The body parametrises a potential `U(r, t | pose)` over the cube; the sphere follows `F = -grad U` (existing `m r'' = F - gamma r'`). The force field is the object of study, not a hidden mapping.

**Stages (each a hypothesis, none implemented).**
1. *Attractor.* The hand places an attractor in the volume (`F = -k (r - target)`, as `WellField`). A sign switch gives push, attract or repel, selectable in the control panel. Visualise the field (slice or arrows) and how it changes with time and pose.
2. *Whole-body landscape.* Several pose-graph nodes each add a potential term, so the energy landscape is parametrised by the whole body.
3. *Learned map.* Learn pose to potential per user. Links to #8 and [7.10](/work-packages/wp7-10-whole-body-conditioning).

**Observable.** Time to reach a cue and perceived controllability, per mode, same user and cues.
