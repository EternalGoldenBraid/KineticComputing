---
parent: research/kinetic-interface
nav: "7.7 Adaptive subgraph"
status: active
owner: adaptive-subgraph
issue: 12
date: 2026-12-22
---

# WP7.7: Adaptive keypoint subgraph

Issue [#12](https://github.com/EternalGoldenBraid/KineticComputing/issues/12). Control quality and compute versus the number of interpreted nodes; dynamic subgraph switching.

**Status: active (owner: adaptive-subgraph).** Design note: [adaptive subgraph](/research/adaptive-subgraph). `interface/graph.py` and 7 tests exist; the benchmark is next. The owner updates this page and the issue.

- 2026-12-22: design note and `interface/graph.py` (skeletons, presets, selector with hysteresis) landed in 54ad3d4; hand21 layout agreed with WP7.6. Next: benchmark of acquisition, overshoot, latency and compute versus nodes.
- 2026-12-22: synthetic benchmark done: [results](/experiments/2026-12-22-subgraph-control). `HandNormaliser` (hand21, rest-wrist origin, size-ratio z) added to `graph.py`. Open: mapper hook for a normaliser and re-anchoring on switch (request to kinetic-dev); live check with `--hand-live`; real-occlusion behaviour.
