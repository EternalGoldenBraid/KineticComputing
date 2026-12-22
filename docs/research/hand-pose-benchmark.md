---
parent: research/index
nav: "Hand-pose benchmark"
---

# Hand-pose benchmark (WP7.6)

**Status: finding, hypothesis-level.** One recording, one person, one lighting, laptop CPU. Work package: [WP7.6](/work-packages/wp7-6-hand-pose-benchmark), issue #11. Parent: [WP7 Kinetic interface](/research/kinetic-interface).

## Result in one line

On a still hand held close to the laptop webcam, the MediaPipe HandLandmarker wrist moved far less than the body-pose wrist (std 1.6 px against 110 px of 640), RTMPose-hand was in between (4.3 px) and four times slower, and a One-Euro filter roughly halved jitter for both hand models. In the fast wave MediaPipe lost the hand in 73 % of frames. This run is too slow (5 to 7 fps) to say anything about filter lag.

## What was done

- **Setup:** laptop webcam, one hand close to the camera, one recording (`data/hand/run1.jsonl`, not committed): 10 s still, then 10 s of fast left-right waving.
- **Models, all run live on the same camera frame** so they see identical input; only landmarks and timings are saved, no video (privacy):
  MediaPipe Pose Landmarker lite (wrist), MediaPipe HandLandmarker (VIDEO mode, tracking between frames), RTMPose-hand via rtmlib + onnxruntime (CPU, `lightweight` mode, detector every frame).
- **Filters, applied offline** to the raw wrist in image units: none, One-Euro (min cutoff 1, beta 3) and One-Euro (0.5, 10).
- **Metrics:** still-phase jitter std in px after removing a 1 s moving average (noise, not drift); lag as the shift that best aligns filtered to raw wrist in the fast phase (filter lag only); missing rate; estimator latency.

## Results

Still-phase wrist jitter (px of 640; n = 51 frames, one recording; no spread across recordings is available):

| Estimator | none | One-Euro (1, 3) | One-Euro (0.5, 10) | Missing, fast wave | Latency p50 / p95 |
| --- | --- | --- | --- | --- | --- |
| MediaPipe Pose wrist | 110 | 86 | 100 | 0 % | 27 / 61 ms |
| MediaPipe HandLandmarker | 1.6 | 0.9 | 0.8 | 73 % | 23 / 60 ms |
| RTMPose-hand | 4.3 | 2.1 | 2.0 | 0 %* | 114 / 226 ms |

\*RTMPose-hand always returns a hand (mean score 0.58) and its wrist jumps to the image edge between wave peaks (second figure), so "0 % missing" here includes false detections. It needs a score gate before use.

**How to read it (hypotheses, not conclusions):**

- The body-pose wrist sits about 0.18 image widths from the visible hand at close range; the pose model is probably guessing the wrist when only a hand is in view. A hand model is the better wrist source in this setting.
- Frame rate was 5.1 fps (still) and 7.3 fps (fast wave) because three models ran serially in one loop. At that sampling the measured filter lag (0 to 15 ms) is below the frame interval (about 136 ms) and not trustworthy; the high missing rate of MediaPipe in the fast wave is probably tracking loss from large frame-to-frame motion at low fps, not a model limit.
- Depth: not yet measured. RTMPose-hand is 2D only. MediaPipe z is relative; a hand-scale proxy (wrist to middle knuckle length in image units) is a hypothesis for z and is not tested here.

<iframe src="/exp/hand-pose-benchmark/jitter.html" style="width:100%;height:480px;border:0;background:#111418" title="Wrist jitter and missing rate"></iframe>

*Left: jitter std (log scale); bar patterns are the filter. Right: share of frames with no wrist in the fast wave, no filter. Colour per estimator is from `palette.py`.*

<iframe src="/exp/hand-pose-benchmark/trace.html" style="width:100%;height:640px;border:0;background:#111418" title="Wrist x over time"></iframe>

*Raw wrist x (px) over time, both phases; gaps are frames with no detection.*

## Re-record (next)

To get a usable rate, run the hand model alone and wave more slowly (about one left-right cycle per second, hand fully in view):

```
uv run --group camera python -m kineticcomputing.interface.hand_bench record --out data/hand/run2.jsonl --models mediapipe-hand
uv run python -m kineticcomputing.interface.hand_bench analyse data/hand/run2.jsonl
```

Then add RTMPose-hand in a separate session once an acceptable fps is reached on its own.

## Survey and ranking (desk, unmeasured)

See [WP7.6](/work-packages/wp7-6-hand-pose-benchmark) for the candidate list and ranking.

**User remark, recorded as given:** the demo Nicklas remembers was an FPV drone flown through an industrial area outdoors, and it looked very stable. It was not found in public sources; no claim about its pipeline is made.

## Reproduce

Script `src/kineticcomputing/interface/hand_bench.py`; figures `src/kineticcomputing/interface/hand_plots.py`.

```
uv run python -m kineticcomputing.interface.hand_bench analyse data/hand/run1.jsonl
uv run python -m kineticcomputing.interface.hand_plots data/hand/run1.jsonl docs/public/exp/hand-pose-benchmark
```
