---
parent: work-packages/wp7-7-adaptive-subgraph
nav: "WP7.7 Adaptive subgraph"
---

# WP7.7: Adaptive keypoint subgraph

**Status: design note, finished (work package done).** Measured through the wrist mapper, since replaced by flux ([decision 0004](/decisions/0004-flux-baseline)). Source: [issue #12](https://github.com/EternalGoldenBraid/KineticComputing/issues/12), part of [WP7](/research/kinetic-interface). Nothing here is an accepted decision.

## Question

The control pipeline needs only a few keypoints (today: right wrist, shoulders as origin and scale). How does control quality change with the number of interpreted nodes, and can the pipeline switch to a smaller subgraph when parts of the body leave the image (laptop on the lap: shoulders and hand visible, hips and legs not)?

## Proposal

- **Skeleton**: named nodes and edges of one estimator layout. Registered: `mp_pose33` (MediaPipe pose) and `hand21` (MediaPipe hand order, also used by RTMW, WiLoR, HaMeR; agreed with WP7.6).
- **Subgraph**: a named node subset of a skeleton, with `required` nodes (all must be visible) and an `anchor` pair giving the body-relative origin and unit. Presets for `mp_pose33`: `full_body` (33), `upper_body` (25), `hand_torso` (8: shoulders, hips, right hand), `hand_torso_nohips` (6). A pose-only 'hand' subgraph was dropped: without shoulders the pose landmarks have no stable origin or unit. Hand-only control uses the hand model instead: `hand21` plus `HandNormaliser` (origin = rest wrist in the image, unit = rest hand size scaled to shoulder-width equivalents, z = hand-size ratio as a depth proxy; hypothesis-level).
- **SubgraphSelector**: the richest subgraph whose required nodes are visible and which fits a node budget, with hysteresis (3 frames to leave, 10 to return) so single-frame flicker does not switch.
- Code: `src/kineticcomputing/interface/graph.py`; no estimator imports. The existing `pose.normalise` is the `full_body` case.

## Hypotheses (to be tested, not claimed)

- **H-a** Acquisition time, overshoot and latency of the sphere task are insensitive to the number of interpreted nodes above the minimal hand subgraph, because the baseline mapper reads one wrist.
- **H-b** Compute per frame grows roughly linearly with nodes interpreted, but is small next to estimator inference, so the budget matters mainly for the estimator choice (full pose vs hand model), not the mapper.
- **H-c** A selector with hysteresis keeps control continuous across a visibility drop, at the cost of a bounded switching delay.

## Measurement protocol

Inputs: `scripted_motion` and `synthetic_log` (no camera). Conditions: each subgraph preset, plus a visibility-drop scenario (hips and legs hidden mid-sequence). Metrics: acquisition time, overshoot, input-to-force latency, mapper compute time per frame; mean ± SD with n across seeds. Results go into an experiment page with a dark interactive Plotly figure, the script and the command.

## Open questions

- Hand landmarks come in a hand-local frame; aligning them with the pose wrist is not guaranteed (WP7.6 to measure scale and z).
- Hand models give a hand-level score, not per-node visibility; the selector then sees one value for 21 nodes.
- Pose switching changes the normalisation anchor; the mapper's calibrated neutral may need re-anchoring (needs a change in `pose_control.py`, owned by kinetic-dev).
