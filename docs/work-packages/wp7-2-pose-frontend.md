---
parent: research/kinetic-interface
nav: "7.2 Pose frontend"
status: done
owner: kinetic-dev
issue: 6
date: 2026-12-22
---

# WP7.2: Pose frontend with replayable log

Issue [#6](https://github.com/EternalGoldenBraid/KineticComputing/issues/6). Webcam MediaPipe pose, `pose-log-v1` JSONL, replay and summary.

**Status: done (first version).** Measured 12–18 fps, 14–15 ms estimator latency (not end-to-end), 0–10 % missing on one laptop. The pose input is still the front end of the current interface ([WP7](/research/kinetic-interface)).

## Notes (first version)

Laptop webcam → MediaPipe Pose Landmarker (lite, 33 landmarks, world coordinates in metres) → timestamped pose log → live view. A replayer re-emits a log on its recorded clock into the same view, so everything downstream can be tested without a camera or a person.

- Code: `src/kineticcomputing/interface/pose.py` (log format, normalisation, replay, summary; no camera imports) and `capture.py` (camera, estimator, view). The camera libraries are an optional dependency group: `uv run --group camera ...`.
- Live: `uv run --group camera python -m kineticcomputing.interface.capture --seconds 15 --out data/poses/run1.jsonl`. Replay: `... capture --replay data/poses/run1.jsonl`. The model file goes in `data/models/` (URL in the module docstring).
- Privacy: camera frames are shown on screen only. The log holds landmark coordinates, visibility and latency, never images; `data/` is gitignored.
- Missing data: a frame without a detection is logged with `lm: null` and kept as a gap, not interpolated.
- Normalised pose: origin at the shoulder midpoint, unit = shoulder width, y up, z toward the camera. The shoulders rather than the hips because a laptop camera does not see the hips: in the first live runs hip visibility was about 0 while the shoulders were at 1.0. Missing when either shoulder has visibility below 0.5.

First live measurements (one person, one laptop camera 0, one session, upper body in view):

| Run | Frames | fps | Missing | Latency p50 / p95 |
| --- | --- | --- | --- | --- |
| 1 (8 s) | 135 | 17.6 | 9.6 % | 14 / 21 ms |
| 2 (10 s) | 118 | 12.5 | 0 % | 15 / 20 ms |

Latency here is estimator time per frame (capture to landmarks), not end-to-end camera-to-display. The frame rate is capped by the camera, the estimator and the on-screen view together and varied between runs; it was not tuned. Run 1 started before the user was in view, which is where its gaps come from. Two runs are an anecdote, not a benchmark.

![Replay view, synthetic log](/kinetic-interface/pose-replay-synthetic.png)

The image is the view driven by a synthetic log (a made-up figure), not a recording of a person.

### Limits

- The estimator is used as is; nothing here evaluates its accuracy.
- Wrist visibility varied between runs (one wrist about 0.1 in run 2), so any later mapping should use confidence.
- Synthetic-log tests cover the format, normalisation invariance, gaps and replay order (4 tests); the live path has no automated test.
- The log carries no camera calibration, so depth (z) is the estimator's own scale.
