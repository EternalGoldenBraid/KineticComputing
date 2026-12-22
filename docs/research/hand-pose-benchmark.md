---
parent: research/index
nav: "Hand-pose benchmark"
---

# Hand-pose benchmark (WP7.6)

**Status: finding, hypothesis-level.** One recording, one person, one lighting, laptop CPU. Work package: [WP7.6](/work-packages/wp7-6-hand-pose-benchmark), issue #11. Parent: [WP7 Kinetic interface](/research/kinetic-interface).

## Result in one line

On a still hand held close to the laptop webcam, the MediaPipe HandLandmarker wrist moved about 30 times less than the body-pose wrist (std 2.0 px against 63 px of 640 in run 2, unfiltered), and a One-Euro filter cut hand-model jitter by about a quarter to a half. At 12.5 fps the filter adds about 95 ms of lag. The hand model lost the hand in 0.8 % of the slow-wave frames.

## What was done

- **Setup:** laptop webcam, one hand close to the camera, 10 s still then 10 s waving. Landmarks and timings only are saved (`data/hand/run*.jsonl`, not committed); no video.
- **Models run live on the same frame**, so they see identical input: MediaPipe Pose Landmarker lite (wrist), MediaPipe HandLandmarker (VIDEO mode, tracking between frames), and in run 1 also RTMPose-hand (rtmlib + onnxruntime, CPU, `lightweight`).
- **Run 2 (primary):** MediaPipe Pose and HandLandmarker, slow wave, 12.5 fps. **Run 1 (confounded first run):** all three models serially, 5 to 7 fps, fast wave; the low rate and the fast wave make its missing rate and lag unusable.
- **Filters, applied offline** to the raw wrist in image units: none, One-Euro (min cutoff 1, beta 3), One-Euro (0.5, 10).
- **Metrics:** still-phase jitter std in px after removing a 1 s moving average (noise, not drift); lag as the shift best aligning filtered to raw wrist in the wave phase (filter lag only); missing rate; estimator latency.
- **Pose wrist matching:** the pose wrist that is nearest the hand wrist is used, chosen per phase because the hand changed between phases. Matching is by position only, so the pose wrist may not be the same physical point; an earlier global choice compared the resting other wrist and gave a wrong, flattering 3.5 px.

## Results, run 2 (primary; n = 126 still frames, 12.5 fps, one recording, no spread across recordings)

| Estimator | none | One-Euro (1, 3) | One-Euro (0.5, 10) | Filter lag (1, 3) | Missing, wave | Latency p50 / p95 |
| --- | --- | --- | --- | --- | --- | --- |
| MediaPipe Pose wrist | 63 px | 48 | 56 | 60 ms | 0 % | 11 / 19 ms |
| MediaPipe HandLandmarker | 2.0 px | 1.4 | 1.5 | 95 ms | 0.8 % | 11 / 19 ms |

Jitter is std in px of 640. Filter lag is quantised by the 80 ms frame interval, so 95 ms means one to two frames.

**Run 1 (confounded, n = 51 still frames, 5 to 7 fps):** pose wrist 110 px, HandLandmarker 1.6 px, RTMPose-hand 4.3 px (2.0 with One-Euro). The fast wave gave 73 % missing for HandLandmarker (sampling-limited, large motion between frames). RTMPose-hand returned a detection every frame (mean score 0.58), including false ones, so its 0 % missing needs a score gate; it was 114 / 226 ms (p50 / p95) on CPU.

**What the data support (hypotheses):**

- In both runs the hand model's still wrist is far steadier than the body-pose wrist at close range, with a different size each time (30 to 70 times), so the size is not reliable but the direction is. Caveat: the pose wrist is matched by position, so this may partly be pose estimating a wrist it can barely see.
- A One-Euro filter reduces hand-model jitter by roughly 30 to 50 % here, at the price of lag that is already a frame or two at 12.5 fps. Filter strength must be tuned against frame rate, not set once.
- RTMPose-hand was less steady than MediaPipe in the one run it was in, and about five times slower on CPU. No reason yet to prefer it over MediaPipe on the laptop; it stays a candidate for the embedded GPU board.
- Depth is not measured. RTMPose-hand is 2D only. A hand-scale proxy for z (wrist to middle knuckle length in image units) is a hypothesis, untested.

<iframe src="/exp/hand-pose-benchmark/jitter.html" style="width:100%;height:480px;border:0;background:#111418" title="Run 2: wrist jitter and missing rate"></iframe>

*Run 2. Left: jitter std (bar patterns are the filter). Right: percent of frames with no wrist in the wave phase, no filter. Colours from `palette.py`.*

<iframe src="/exp/hand-pose-benchmark/trace.html" style="width:100%;height:640px;border:0;background:#111418" title="Run 2: wrist x over time"></iframe>

*Run 2. Raw wrist x (px) over time in both phases; gaps are frames with no detection. In the still phase the pose wrist sits at another image position than the hand wrist, a visible sign of the matching caveat.*

Run 1 figures: [jitter](/exp/hand-pose-benchmark/run1/jitter.html), [trace](/exp/hand-pose-benchmark/run1/trace.html).

## Why 12.5 fps

The frame interval is 80.0 ms with no spread (p5 to p95 all 79.9 to 80.1 ms), while the two models take about 11 ms each, so compute alone would allow about 45 fps. The cap is the camera, not the estimators. Hypothesis: the camera lowers its rate in a dim room (`exposure_dynamic_framerate` is on and auto exposure is in aperture-priority mode, both read from the device without capturing). The camera advertises 30 fps for 640x480 in MJPG and YUYV. Not yet tested; a test is to turn the control off, `v4l2-ctl -d /dev/video0 -c exposure_dynamic_framerate=0`, and brighten the room or lower exposure, then re-record.

## Survey and ranking (desk, then revised)

Candidate list and sources: [WP7.6](/work-packages/wp7-6-hand-pose-benchmark). The desk ranking was MediaPipe HandLandmarker, then RTMPose-hand, then WiLoR. The measurements so far agree on the first place and give no reason to move RTMPose-hand up on the laptop; WiLoR was not measured. The ranking is still hypothesis-level: one person, one lighting, two runs.

**User remark, recorded as given:** the demo Nicklas remembers was an FPV drone flown through an industrial area outdoors, and it looked very stable. It was not found in public sources; no claim about its pipeline is made.

## Reproduce

Script `src/kineticcomputing/interface/hand_bench.py`; figures `src/kineticcomputing/interface/hand_plots.py`.

```
uv run --group camera python -m kineticcomputing.interface.hand_bench record --out data/hand/run3.jsonl --models mediapipe-hand
uv run python -m kineticcomputing.interface.hand_bench analyse data/hand/run2.jsonl
uv run python -m kineticcomputing.interface.hand_plots data/hand/run2.jsonl docs/public/exp/hand-pose-benchmark
```


## Next: RGB vs infrared (hypothesis)

The laptop also has an IR camera (`/dev/video2`, GREY 640x360 at 20 fps; the RGB camera `/dev/video0` is MJPG, up to 30 fps). Nicklas approved trying it. This is a hypothesis: MediaPipe is trained on colour images, so greyscale IR frames may reduce detection or add jitter, and the IR emitter may need a Linux tool to switch on. The comparison is RGB vs IR in the same room; `record --device N` converts greyscale to BGR and prints the driver-reported and achieved fps. Landmarks and timings only; no frames are saved.

```
uv run --group camera python -m kineticcomputing.interface.hand_bench record --out data/hand/run3.jsonl --models mediapipe-hand --device 0   # RGB, after exposure_dynamic_framerate=0
uv run --group camera python -m kineticcomputing.interface.hand_bench record --out data/hand/run4.jsonl --models mediapipe-hand --device 2   # IR
```
