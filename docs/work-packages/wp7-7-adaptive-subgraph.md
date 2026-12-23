---
parent: research/kinetic-interface
nav: "7.7 Adaptive subgraph"
status: done
owner: adaptive-subgraph
issue: 12
date: 2026-12-22
---

# WP7.7: Adaptive keypoint subgraph

Issue [#12](https://github.com/EternalGoldenBraid/KineticComputing/issues/12). Control quality and compute versus the number of interpreted nodes; dynamic subgraph switching.

**Status: done (owner: adaptive-subgraph).** Children of this page: the [design note](/research/adaptive-subgraph) and the [synthetic benchmark](/experiments/2026-12-22-subgraph-control). `interface/graph.py` (skeletons, subgraph presets, selector with hysteresis, `HandNormaliser`) and its tests exist.

**Finding (hypothesis-level, synthetic data).** The number of interpreted nodes did not change control timing: the wrist mapper reads one wrist, so every subgraph gave the same acquisition, overshoot and latency. The selector kept control when hips and legs left the image, where a fixed full-body subgraph lost it. This was measured through the wrist mapper, which [decision 0004](/decisions/0004-flux-baseline) replaces by flux; it says nothing yet about how the node set affects flux.

- 2026-12-22: design note and `interface/graph.py` (skeletons, presets, selector with hysteresis) landed in 54ad3d4; hand21 layout agreed with WP7.6. Next: benchmark of acquisition, overshoot, latency and compute versus nodes.
- 2026-12-22: synthetic benchmark done: [results](/experiments/2026-12-22-subgraph-control). `HandNormaliser` (hand21, rest-wrist origin, size-ratio z) added to `graph.py`. Open: mapper hook for a normaliser and re-anchoring on switch (request to kinetic-dev); live check with `--hand-live`; real-occlusion behaviour.
- 2026-12-22: `PoseToForce.normalise_fn` and `reanchor()` landed (da88f49); the benchmark now uses the hook. **Proposed next experiment (small):** feed recorded run3 landmarks (`img21` from hand-pose-research, including a slow move toward and away from the camera) through `HandNormaliser`, and the pose wrist from the same recording through `Subgraph.normalise`, into `PoseToForce`. Compare wrist SD while still, force SD, and depth-proxy z against the pose z, replacing the assumed noise with measured noise. Needs Nicklas to record run3.
- 2026-12-22: run3 (still + wave) through `HandNormaliser`: measured still SD 0.002-0.005 shoulder widths (assumed 0.0013); wave peak 0.24 is just under the 0.25 dead zone, so a hand-specific dead zone/gain is open. Depth proxy untested: needs a toward/away run (run5).
