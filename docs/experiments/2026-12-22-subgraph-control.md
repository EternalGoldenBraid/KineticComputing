---
parent: experiments/index
nav: "Subgraph control"
owner: adaptive-subgraph
date: 2026-12-22
status: done
verdict:
  result: supported
  claim: "In this synthetic setting, sphere-control timing is the same for every subgraph (the mapper reads one wrist), the hand model gives a steadier wrist, and the selector keeps control when hips and legs leave the image while a fixed full-body subgraph loses it."
  confidence: hypothesis
nodata: all landmarks are synthetic (scripted motion plus assumed noise); no camera or human data
topic: kinetic-interface
question: "How do control quality (acquisition time, overshoot, latency) and compute depend on the number of interpreted keypoint nodes, and does subgraph switching keep control when body parts leave the image?"
card:
  gist: "Run the unchanged pose-to-force mapper on synthetic scripted motion through each subgraph preset and the hand model; hide hips and legs mid-move to test the selector."
  tests:
    - {id: nodes-vs-quality, name: "Acquisition and overshoot independent of node count", state: done, doer: adaptive-subgraph, rank: 1}
    - {id: hand-steadier, name: "Hand-model wrist steadier than pose wrist", state: done, doer: adaptive-subgraph, rank: 2}
    - {id: selector-continuity, name: "Selector keeps control when hips and legs drop", state: done, doer: adaptive-subgraph, rank: 3}
---

# Subgraph control: quality and compute versus interpreted nodes

2026-12-22. **Done as a synthetic check; every number is a hypothesis, not a measurement of a person.** Work package: [WP7.7](/work-packages/wp7-7-adaptive-subgraph), issue #12. Design: [adaptive subgraph](/research/adaptive-subgraph). Back to [Experiments](/experiments/).

## Result in one line

Acquisition time (167 ms, 5 frames) and overshoot (<0.1 %) did not change between 6 and 33 interpreted nodes. The hand model's wrist was about 7× steadier than the pose wrist (SD 0.0013 vs 0.0092 shoulder widths). When hips and legs were hidden mid-move, the selector kept the force identical to the unhidden run (RMSE 0) after one switch to `upper_body`; a fixed `full_body` subgraph lost the signal (RMSE 1.81).

## What was done

- **Input:** `scripted_motion` (rest, then up, right, toward, each held and returned; 30 fps). It is rendered as pose landmarks for the pose subgraphs and as hand21 image landmarks for the hand model.
- **Assumed noise (not measured):** pose landmarks SD 0.008 m; hand image landmarks SD 0.0004 image heights, chosen so the hand model is about 10× steadier, in line with the WP7.6 jitter finding. Camera distance 1 m, shoulder width 0.4 m, hand length 0.09 m.
- **Pipeline:** the unchanged `PoseToForce` (One-Euro smoothing, dead zone, force smoothing). Each subgraph supplies only the normalised wrist: `Subgraph.normalise` for pose, `HandNormaliser` for hand21 (z from hand-size ratio).
- **Metrics:** per segment, acquisition time (90 % of plateau), overshoot, latency (10 % of plateau); filtered wrist SD while still; mapper compute per frame. Mean ± SD over n = 10 noise seeds (0–9); the seeds change only the noise.
- **Drop scenario:** hips and legs hidden from 0.3 s into the first movement. Fixed `full_body`, fixed `upper_body` and the `SubgraphSelector` are compared by force RMSE against the unhidden `upper_body` run.

## Results

<iframe src="/exp/adaptive-subgraph/summary.html" style="width:100%;height:780px;border:0;background:#111418" title="Subgraph control summary"></iframe>

Mean ± 1 SD, n = 10 noise seeds. Raw numbers: [metrics.json](/exp/adaptive-subgraph/metrics.json).

- **H-a (supported, trivially):** acquisition is 167 ms (one condition, `hand21` toward: 183 ± 18 ms) and overshoot is below 0.1 %, for all subgraphs. The mapper reads one wrist and the step input is faster than the filters, so node count cannot matter here. Latency is under one frame (33 ms) everywhere, because the input is an instantaneous step; estimator latency is not simulated.
- **H-b (not discriminated):** compute is 22–26 µs per frame with SD of 7–11 µs, no trend with node count. The mapper's filters dominate; any difference is within the spread. Estimator inference time (WP7.6) is the real cost.
- **Hand model:** steadier wrist, as assumed in the noise levels, so this part is built in rather than discovered. The new information is that the hand normalisation (rest-wrist origin, size-ratio z) works through the unchanged mapper, including `toward`, which is slightly slower (183 vs 167 ms) because depth from scale starts below the reach.
- **H-c (supported):** one switch per run, no signal loss, force identical to the unhidden run. All pose subgraphs share the shoulder anchor, so a switch between them changes nothing in the normalised wrist; this would not hold across anchors (pose to hand model), which needs re-anchoring in the mapper.

## What we learned

- For a one-wrist mapper, choosing a smaller subgraph costs nothing in control timing; the reasons to choose are visibility and estimator cost, not mapper cost.
- Hand-only control needs its own normalisation and a depth proxy; both work through the unchanged mapper in simulation.
- Switching between subgraphs with the same anchor is free; switching anchors (pose to hand model) needs mapper re-anchoring and a smoother reset (change request to kinetic-dev).

## Limits

Synthetic landmarks and assumed noise. No real occlusion behaviour (estimators hallucinate hidden joints rather than report them missing; visibility thresholds are untested). Hand-size depth is a proxy never compared to ground truth. Hand and pose landmarks are not aligned in one frame, so switching pose to hand21 live is untested.

*Script `src/kineticcomputing/experiments/subgraph_bench.py` · regenerate: `uv run python -m kineticcomputing.experiments.subgraph_bench --seeds 10`.*
