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

## Reproduce

Script `src/kineticcomputing/interface/hand_bench.py`; figures `src/kineticcomputing/interface/hand_plots.py`.

```
uv run --group camera python -m kineticcomputing.interface.hand_bench record --out data/hand/run3.jsonl --models mediapipe-hand --device 0   # run 4: --device 2 (IR)
uv run python -m kineticcomputing.interface.hand_bench analyse data/hand/run3.jsonl
uv run python -m kineticcomputing.interface.hand_plots data/hand/run3.jsonl docs/public/exp/hand-pose-benchmark
uv run python -m kineticcomputing.interface.hand_plots compare data/hand/run3.jsonl data/hand/run4.jsonl docs/public/exp/hand-pose-benchmark
```
