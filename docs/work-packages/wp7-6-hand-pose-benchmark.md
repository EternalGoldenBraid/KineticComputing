---
parent: research/kinetic-interface
nav: "7.6 Hand-pose benchmark"
status: active
owner: hand-pose-research
issue: 11
date: 2026-12-22
---

# WP7.6: Hand-pose model survey and benchmark

Issue [#11](https://github.com/EternalGoldenBraid/KineticComputing/issues/11). Verify the survey, benchmark candidates on the laptop webcam, then on an embedded GPU board.

**Status: active (owner: hand-pose-research).** The owner updates this page and the issue as results arrive; the benchmark itself goes on its own experiment page.

**Progress.**

- 2026-12-22: scoped plan posted on #11; keypoint output will follow `hand21` (MediaPipe order) per WP7.7. Survey verification and laptop baseline next.
- 2026-12-22: **desk survey, unmeasured (hypothesis).** No public "hand-tracking FPV drone on an embedded GPU board" demo found (LinkedIn is login-walled). Closest public candidates, both body-pose based: [ArthurFDLR/drone-gesture-control](https://github.com/ArthurFDLR/drone-gesture-control) (small embedded GPU board, TensorRT-Pose + classifier, 9.5-13 Hz stated, no filter mentioned, MIT; README read) and a gesture-drone repo by GitHub user alien4rmspace (embedded GPU board, YOLO26s-pose + person tracker/ReID, MediaPipe hand models on TensorRT; write-up only, no source). [kinivi/tello-gesture-control](https://github.com/kinivi/tello-gesture-control) (MediaPipe hands, PC) is a gesture-mapping reference, unverified. The stable look in such demos is plausibly tracking-mode landmarks plus filtering plus a hand close to the camera; none of this is verified.
- 2026-12-22: **ranking for close-range stability (hypothesis, from architecture not measurement):** (1) MediaPipe HandLandmarker in VIDEO mode (21 pts, tracking between frames, Apache-2.0, `pip install mediapipe`) plus One-Euro; (2) RTMPose-hand via rtmlib + onnxruntime (21 pts 2D, Apache-2.0 code, weights licence unverified, per-frame unless `det_frequency` works for Hand) plus One-Euro; (3) WiLoR / WiLoR-mini (3D MANO, per-frame, heavy, MANO non-commercial, mini has no licence file); HaMeR and YOLO-pose hand variants are slower or AGPL. No newer verifiable 2025-2026 model beyond WiLoR. No head-to-head jitter benchmark found; measuring it is the next step.
- 2026-12-22: laptop baseline code added: `interface/hand.py` (MediaPipe adapter, hand21 order, hand-level score as `vis`) and `interface/hand_bench.py` (jitter std of a still wrist, filter lag on a fast move, fps, latency, missing rate; body-pose wrist vs hand wrist). Needs a recording by the user (10 s still, 10 s waving; no frames stored).
- 2026-12-22: RTMPose-hand adapter (`RtmHand`, `from_rtm`; 2D only, per-keypoint scores, not run yet: rtmlib not installed) and multi-model recording added. All models run live on the same frame in one session so they compare on identical input with only landmarks saved. Waiting for Nicklas's recording.
- 2026-12-22: first measurement on one recording (hypothesis): still-wrist jitter MediaPipe hand 1.6 px, RTMPose-hand 4.3 px, body-pose wrist 110 px (of 640); One-Euro roughly halves hand-model jitter; MediaPipe lost the hand in 73% of fast-wave frames at 5-7 fps (sampling limited, models ran serially). Results: [hand-pose benchmark](/research/hand-pose-benchmark). Next: re-record MediaPipe alone at higher fps; hand-only normalisation with adaptive-subgraph (7.7).
- 2026-12-22: run2 (MediaPipe Pose + HandLandmarker, slow wave, 12.5 fps) is now the primary comparison; run1 marked confounded. Still-wrist jitter 2.0 px (hand) vs 63 px (pose, matched per phase; an earlier global match compared the wrong wrist). fps is camera-capped (80.0 ms frame interval, compute ~11 ms/model); hypothesis: dynamic-framerate exposure. Ranking unchanged, still hypothesis.
- 2026-12-22: run3 (RGB, 30 fps) and run4 (IR, 19.8 fps) analysed (hypothesis). At 30 fps in a lit room the pose wrist and HandLandmarker are equally steady (~2 px std of 640); One-Euro halves per-frame noise at 30-50 ms lag. IR hand wrist is steadiest (0.9 px RMS) but detections alternate frame by frame (50% missing; emitter strobe suspected), pose fails on 79% of IR frames. z-from-scale check inconclusive: run3 has no toward/away motion. Status stays active. Next: toward/away run, IR strobe check, RTMPose-hand at 30 fps, embedded GPU board. Results: [hand-pose benchmark](/research/hand-pose-benchmark).
- 2026-07 multi-hand: `MediaPipeHand(num_hands=2).detect_all()` returns hand21 frames with stable `track_id` (handedness, then nearest wrist) and mirror-corrected `handedness`; `hand_bench record --hands 2` logs all hands. Unit-tested on synthetic results only; not yet run live (hypothesis).

## Joint camera fusion (Cairn, 2026-12-26, proposal, synthetic)

`src/kineticcomputing/interface/fuse_joint.py`, `tests/test_fuse_joint.py`. Instead of blending per-camera estimates (`fuse.blend`, late fusion), one latent state per node (position and velocity in the common plane, constant-velocity prior) takes one Gaussian factor per camera that detected the node: y = A x + b + e with R = (bias² + sd² / max(conf, conf_min)) / trust. A camera without a detection adds no factor; the information-form posterior gives mean and covariance per node plus `share`, the fraction of the frame's information each camera supplied.

API: `JointFuser(n, {name: Camera(A, b, sd, bias)})`, `Camera.from_mapping(fuse.Mapping, sd=, bias=)` (similarity), `update(t, {cam: (y, conf, ok)}) -> Posterior(mean, cov, ok, share, cams, vel)`, `set_active(names)` (the multiselect), `set_trust(cam, v)`, `trust_from_blend(w)`, `Posterior.dominant()`.

Test (5 seeds, 4 nodes, 200 frames at 30 fps; rgb sd 0.04 with 40 % missing, ir sd 0.06 with 50 % missing, through a rotated and scaled ir map): RMSE joint 0.032 ± 0.001, rgb alone 0.037 ± 0.001, ir alone 0.060 ± 0.002; joint wins on every seed. The filter equals the batch MAP over the whole history for the last state (mean 1e-6, covariance 1e-5). The gain over the best single camera is modest (about 12 %) because the dynamics prior already bridges dropouts. Not tested on real cameras; the noise and bias floor are guesses until measured; a homography map needs the points mapped first (`Camera()` with A = I).
