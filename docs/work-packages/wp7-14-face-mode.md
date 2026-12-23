---
parent: research/kinetic-interface
nav: "7.14 Face mode"
status: proposed
owner: unassigned
issue: 19
date: 2026-12-23
---

# WP7.14: Face mode

Issue [#19](https://github.com/EternalGoldenBraid/KineticComputing/issues/19). Proposal from Nicklas, 2026-12-23. Nothing here is implemented or validated.

**Idea.** A face input alongside hand and body. Distinct face keypoints map to the whole control volume, so the face is another way to parametrise the force field.

**Input candidate (unverified for our setup).** MediaPipe Face Landmarker: dense face landmarks, a head-pose transform and expression blendshapes, on the same camera path as the hand adapter. Needs a model file in `data/models/`, and the same privacy rule as other camera input: landmarks and timings only, no frames saved.

## Stages

1. *Head and expression.* Head pose (yaw, pitch, roll) places an attractor in the cube, as the hand does in [7.11](/work-packages/wp7-11-pose-force-field). Mouth-open and brow-raise blendshapes modulate strength or switch modes.
2. *Keypoints as sources.* Named keypoints (nose tip, eye corners, mouth corners, brows, jaw) each contribute a potential term in the volume, joining the whole-body landscape of 7.11 and [7.13](/work-packages/wp7-13-body-flux-force).
3. *Learned map.* Per-user mapping from face configuration to field, linked to #8.

## Open questions

- Which mapping is intended: face position in the image to a position in the volume, or face configuration (expression) to field shape? Stage 1 assumes head pose to position.
- Head pose is coupled to gaze and posture, so unintended motion will move the sphere. A dead zone and recalibration, as for the wrist, apply.
- Combining face with hand or body (two inputs at once) needs the multi-input design; not scoped here.

**Observable.** Time to reach a cue and perceived controllability with head pose versus hand, same cues; jitter of head-pose output at rest.

## Progress

- 2026-12-23 (hand-pose-research): adapter `interface/face.py` (`MediaPipeFace.detect(bgr, t) -> FaceFrame`: 478 landmarks, head transform, yaw/pitch/roll, named keypoints, blendshapes, latency) and `interface/face_bench.py` (record/analyse jitter at rest). Unit-tested on synthetic data; the model loads and runs on a blank frame. No live measurement yet (hypothesis). Model: `data/models/face_landmarker.task` (gitignored; URL in the `face.py` docstring). Recording: `uv run python -m kineticcomputing.interface.face_bench record --out data/face/run1.jsonl`, then `analyse data/face/run1.jsonl`.
