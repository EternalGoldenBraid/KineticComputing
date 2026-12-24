---
parent: work-packages/wp7-6-hand-pose-benchmark
nav: "Hand-pose benchmark"
---

# Hand-pose benchmark (WP7.6)

**Status: finding, hypothesis-level.** Four short recordings, one person, one room, laptop CPU. Work package: [WP7.6](/work-packages/wp7-6-hand-pose-benchmark), issue #11. Part of [WP7](/research/kinetic-interface).

## Result in one line

With the RGB camera at 30 fps and a lit room, MediaPipe HandLandmarker and the body-pose wrist were equally steady on a still hand (about 2 px std of 640), so the large pose-wrist jitter of the earlier runs (63 to 110 px) was tied to the dim, 5 to 12 fps conditions, not to the pose model alone. The hand model's lasting advantages here are finger landmarks and a hand-scale signal, not wrist steadiness; a One-Euro filter cut frame-to-frame jitter by about half for both. The IR camera gave the steadiest hand wrist but only on every second frame.

## What was done

- **Setup:** laptop, one hand close to the camera, 10 s still then 10 s waving; landmarks and timings only (`data/hand/run*.jsonl`, not committed), no video. MediaPipe Pose (lite) and HandLandmarker (VIDEO mode) run live on the same frame.
- **Runs:** run 3 (**primary**) RGB, 30 fps, `exposure_dynamic_framerate` off, brighter room, slow wave; run 4 IR camera (`/dev/video2`, GREY 640x360, 19.8 fps), same room; run 2 RGB 12.5 fps, dim; run 1 confounded first run (5 to 7 fps, fast wave, three models serially, RTMPose-hand included).
- **Filters, applied offline** to the raw wrist in image units: none, One-Euro (1, 3), One-Euro (0.5, 10). The filter restarts only after a gap longer than 0.5 s.
- **Metrics:** still-phase jitter as std after removing a 1 s moving average (slow wobble excluded) and as RMS of frame-to-frame change (sample noise); lag of the filtered wrist behind the raw wrist in the wave phase (filter only; quantised by the frame interval); missing rate; estimator latency.
- **Pose wrist matching:** the pose wrist nearest the hand wrist, chosen per phase. In run 3 the offset is steady (std about 2 to 3 px), so it is the same point.

## Results, run 3 (RGB, 30 fps; n = 298 still frames; one recording, no spread across recordings)

| Estimator | Jitter std, none | Jitter RMS, none | RMS, One-Euro (1, 3) | RMS, One-Euro (0.5, 10) | Lag (1, 3) / (0.5, 10) | Missing, wave | Latency p50 / p95 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MediaPipe Pose wrist | 2.2 px | 1.46 px | 0.45 | 0.48 | 45 / 20 ms | 0 % | 9 / 18 ms |
| MediaPipe HandLandmarker | 2.1 px | 1.46 px | 0.67 | 0.78 | 50 / 30 ms | 5.3 % | 8 / 18 ms |

The std (slow wobble) barely changes with the filter (2.1 to 2.0 for the hand model) because it measures movement slower than the filter cutoff; the RMS (per-frame noise) drops by 54 % (hand) and 69 % (pose). Lag is quantised by the 33 ms frame interval.

## RGB vs IR (hypothesis; same room, hand model)

| | RGB (run 3) | IR (run 4) |
| --- | --- | --- |
| Frame rate | 30 fps | 19.8 fps |
| Frames with no hand, wave | 5.3 % | 50 % |
| Still jitter RMS, none / One-Euro (1, 3) | 1.46 / 0.67 px | 0.88 / 0.36 px |
| Estimator latency p50 / p95 | 8 / 18 ms | 16 / 27 ms |
| Pose wrist missing | 0 % | 79 % |

The IR hand detections alternate frame by frame (detected, missing, detected, ...; every run of either kind is one frame long). Hypothesis: the IR camera strobes its emitter on alternate frames, so every second frame is dark; the useful rate is then about 10 fps and the jitter figure comes from lit frames only. The body-pose model mostly fails on IR frames (79 % missing). IR therefore looks steadier on the frames that work, but is not a drop-in replacement; confirming the strobe needs a look at the frame brightness sequence (a per-frame mean intensity, no image saved).

<iframe src="/exp/hand-pose-benchmark/rgb-vs-ir.html" style="width:100%;height:460px;border:0;background:#111418" title="RGB vs IR"></iframe>

*Hand model, run 3 vs run 4. Left: still-wrist frame-to-frame jitter RMS, no filter and One-Euro (1, 3). Middle: frames without a hand in the wave phase. Right: frame rate.*

<iframe src="/exp/hand-pose-benchmark/jitter.html" style="width:100%;height:480px;border:0;background:#111418" title="Run 3: wrist jitter and missing rate"></iframe>

*Run 3. Jitter std per estimator; bar patterns are the filter. Right: frames with no wrist in the wave phase.*

<iframe src="/exp/hand-pose-benchmark/trace.html" style="width:100%;height:640px;border:0;background:#111418" title="Run 3: wrist x over time"></iframe>

*Run 3. Raw wrist x (px) over time in both phases; gaps are frames with no detection.*

## Earlier runs (confounded or low rate)

- **Run 2** (RGB, 12.5 fps, dim): pose wrist 63 px, hand 2.0 px std; hand missing 0.8 %; One-Euro lag 95 ms. [Figures](/exp/hand-pose-benchmark/run2/jitter.html).
- **Run 1** (5 to 7 fps, fast wave, three models serially): pose 110 px, hand 1.6 px, RTMPose-hand 4.3 px (2.0 with One-Euro, 114 / 226 ms latency, always outputs a hand so needs a score gate); hand missing 73 % in the fast wave. [Figures](/exp/hand-pose-benchmark/run1/jitter.html).
- **Why runs 1 and 2 were slow:** run 2's frame interval was exactly 80 ms while compute was about 11 ms per model, so the camera set the rate; with the dynamic-framerate exposure off and more light, run 3 reached 30 fps. That fits the dim-room hypothesis but was not isolated.
- **Why the pose wrist looked so bad then:** a hypothesis, not isolated: at 5 to 12 fps and low light the pose wrist is poorly constrained. An earlier quick comparison that gave pose 3.5 px matched the resting other wrist; per-phase matching fixed that.

## Depth from hand scale (hypothesis, not confirmed)

The hand-scale proxy (wrist to middle knuckle, image units) has a still-hand noise of 2.3 % of its size (std over median, run 3, with one outlier frame), so a toward/away motion smaller than a few percent of the hand size would be lost. Run 3 contains no toward/away motion: the size rose from 94 to 101 px in the first 3 s and stayed flat, wrist height was constant. The proxy also changes with hand rotation, which the wave includes. The z check for adaptive-subgraph is therefore inconclusive; it needs a run with an explicit slow move toward and away from the camera.

## Conclusion and next steps (proposal)

- The jitter complaint is plausibly mostly a frame-rate and lighting effect: at 30 fps in a lit room the pose wrist and the hand model are equally steady, and a One-Euro filter halves per-frame noise at 30 to 50 ms lag. Next in the sandbox: keep the filter, make sure the camera runs at 30 fps (exposure_dynamic_framerate off, light), then judge again.
- The hand model is worth adding when finger landmarks or a hand-scale signal are needed, and when the body is out of view; it lost the hand in 5 % of wave frames (RGB), so a fallback to the pose wrist is sensible.
- Open: toward/away run for the z proxy; IR strobe check; RTMPose-hand at 30 fps and the embedded GPU board benchmark; more than one person and lighting.

**User remark, recorded as given:** the demo Nicklas remembers was an FPV drone flown through an industrial area outdoors, and it looked very stable. It was not found in public sources; no claim about its pipeline is made.

## Survey and ranking (desk, then revised)

Candidate list and sources: [WP7.6](/work-packages/wp7-6-hand-pose-benchmark). The desk ranking was MediaPipe HandLandmarker, then RTMPose-hand, then WiLoR. RTMPose-hand was measured once (run 1, 5 fps) and was less steady and five times slower than MediaPipe on CPU; WiLoR was not measured. The ranking is hypothesis-level.

## 2026-12-24: inference cost and camera rate, dark room, no subject (measured)

Question (from the app's ~9 fps live): is pose inference the bottleneck? Answer: no. Setup: laptop CPU (Intel Core Ultra 5 225U, 14 logical cores), MediaPipe 1.5.0 Tasks, OpenCV 5.1.0, load average 2.7 at the start. Frames were read into RAM and never saved or viewed; every configuration ran on the same 160 frames (first 10 discarded, n = 150 per row). **The room was too dark for RGB detection: frame mean 25 of 255 (std 7), and the hand, face and pose models each detected 0 % of frames.** So these timings are the no-subject case. Hypothesis: that is the slowest path (the detector runs on every frame), and a locked hand is cheaper; it needs the with-subject run (pending, needs light on the user and the app closed).

**Camera read, not the bottleneck (measured, 90 reads each).** RGB delivers 30.0 fps at 640x480 (default YUYV and MJPG) and at 1280x720 MJPG (read 33.3 ms, p95 36 to 37 ms); IR (grey) 19.8 fps (50.5 ms, p95 52 ms).

**Per-frame inference, mean ± SD ms (n = 150), including colour conversion and result unpacking:**

| Configuration | ms | p95 |
|---|---|---|
| pose lite, VIDEO, 640x480 | 11.8 ± 3.3 | 19.1 |
| pose full, VIDEO, 640x480 | 12.6 ± 4.0 | 22.7 |
| hand, VIDEO, 640x480 | 12.5 ± 4.3 | 20.9 |
| face, VIDEO, 640x480 | 6.9 ± 3.6 | 12.4 |
| face + blendshapes + matrix | 8.0 ± 3.9 | 13.6 |
| hand, IMAGE mode (no tracking) | 12.2 ± 4.0 | 21.2 |
| hand, num_hands = 2 | 11.4 ± 3.4 | 19.5 |
| hand at 1280x720 / 480x360 / 320x240 | 13.2 ± 3.5 / 12.6 ± 3.5 / 11.6 ± 3.2 | 21.2 / 20.4 / 18.0 |
| pose lite at 1280x720 / 480x360 / 320x240 | 14.7 ± 4.7 / 13.1 ± 4.1 / 13.4 ± 4.6 | 26.2 / 23.5 / 24.5 |
| cpu_num_threads 1 / 2 / 4 / 8, hand | 13.2 ± 4.6 / 8.5 ± 1.7 / 9.7 ± 1.5 / 9.2 ± 1.6 | 24.0 / 11.6 / 12.0 / 12.4 |
| cpu_num_threads 1 / 2 / 4 / 8, pose lite | 14.0 ± 4.5 / 9.1 ± 1.8 / 9.0 ± 2.1 / 8.8 ± 2.1 | 24.1 / 11.6 / 11.7 / 12.5 |
| GPU delegate (hand, pose) | fails to start: no WebGPU adapter on this machine | |

Reading: about 12 ms per model per frame at any input size, because MediaPipe resizes internally; shrinking the camera image buys nothing. Two or more CPU threads are worth about 4 ms (9 versus 13 ms) and more than two add nothing. Pose full costs the same as lite here. The GPU delegate is not available, and the XNNPACK CPU path is already what runs.

**Loop structure, live over 8 s per row (measured):**

| Models | Loop | Processed fps | Latency, capture to landmarks, mean ± SD ms |
|---|---|---|---|
| hand | blocking (read, infer) | 28.8 | 11.5 ± 3.6 |
| hand | worker thread, latest frame only | 28.8 | 13.7 ± 4.3 |
| pose, hand, face | blocking, in sequence | 27.0 | 14.6 / 27.9 / 35.2 |
| pose, hand, face | one worker thread each, latest frame only | 28.8 | 18.4 / 18.2 / 9.7 |

In the worker layout a simulated 60 Hz app loop ran 0.09 ms late on average (p95 0.13 ms), so inference does not delay it. Both cameras at once with a hand model each in its own thread: RGB 28.8 fps (14 ± 5 ms, n = 220), IR 18.9 fps (15 ± 5 ms, n = 141), matching their camera rates (opening both cameras at once works).

**Conclusions.**
- Confirmed: three models on one CPU fit a 30 fps budget (about 36 ms of work per frame in sequence; 18 ms latency when threaded). Neither the camera nor the models explain 9 fps; the cost is elsewhere in the app loop (the running app was seen at roughly 480 % CPU in a process listing; the cause is not identified here).
- Proposal: run each model in its own worker thread on the latest frame only, with `cpu_num_threads` 2 and 640x480 input. This cuts latency of the slowest model from 35 to 18 ms at the same throughput and leaves the app loop undisturbed. It was not compared on accuracy: with no subject in view there are no landmarks to compare (jitter and dropout remain as in run 3).
- Finding, relevant to the IR and blend work: in this room's light the RGB stream is unusable for detection while the IR camera does not depend on room light. This is one dark frame mean on one evening, so it is a single observation, not a rate.
- Embedded GPU board, later option, no work now: it would need a model build for that board's accelerator (for example ONNX or TensorRT for RTMPose-type models; MediaPipe's GPU delegate is not usable on this laptop and is not a given there), and a way to stream output back, which is the hassle noted.
- Open: the with-subject run (detector versus tracking cost, accuracy under the same protocol as run 3), repeated runs for spread across sessions, and a profile of the app loop.

Data: [perf-run1.json](/perf/perf-run1.json).

## Reproduce

Script `src/kineticcomputing/interface/hand_bench.py`; figures `src/kineticcomputing/interface/hand_plots.py`.

```
uv run --group camera python -m kineticcomputing.interface.hand_bench record --out data/hand/run3.jsonl --models mediapipe-hand --device 0   # run 4: --device 2 (IR)
uv run python -m kineticcomputing.interface.hand_bench analyse data/hand/run3.jsonl
uv run python -m kineticcomputing.interface.hand_plots data/hand/run3.jsonl docs/public/exp/hand-pose-benchmark
uv run python -m kineticcomputing.interface.hand_plots compare data/hand/run3.jsonl data/hand/run4.jsonl docs/public/exp/hand-pose-benchmark
```

Inference cost (2026-12-24 entry): script `src/kineticcomputing/interface/perf_bench.py`.

```
uv run --group camera python -m kineticcomputing.interface.perf_bench all --prompt 30 --json docs/public/perf/perf-run1.json
```
