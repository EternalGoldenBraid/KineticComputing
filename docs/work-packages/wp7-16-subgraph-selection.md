---
parent: research/kinetic-interface
nav: "7.16 Subgraph selection and presets"
status: active
owner: Cairn (adaptive-subgraph)
issue: 21
date: 2026-12-23
---

# WP7.16: Subgraph selection and presets

Issue [#21](https://github.com/EternalGoldenBraid/KineticComputing/issues/21). Proposal from Nicklas, 2026-12-23. Nothing here is implemented.

**Idea.** Treat the full body graph (pose, hands, feet, face) as one node set. The user selects a subgraph, and only those nodes feed the flux. Examples: face as a few keypoints or all of them; foot only, or foot up to the hip; hands only; hands plus feet.

## Representation (proposal)

```text
G = (V, E)        full graph: body 33 + hands 2x21 + face 478 (keypoint subsets)
S ⊆ V             selection, expressed as a node mask m_sel[n] in {0, 1}
m_eff = m · m_sel effective weight fed to flux (visibility times selection)
```

- Selection is a mask over the same tensor, so it composes with the multi-person slots ([7.15](/work-packages/wp7-15-multi-person-state)): no new code path.
- Selectors are named groups (`face.min`, `face.full`, `leg.foot`, `leg.to_hip`, `hand`, ...) and chains along the skeleton ("ankle up to hip") built from the existing graph edges.
- A **preset** is a named selection plus input sources. It sits alongside the current presets (`pose`, `hand`, `face`, `people`).

## Work needed

1. Add feet to the pose adapter output (ankle, heel, foot index are already in the 33-node body model) and a foot-only normaliser.
2. Selector groups and a chain selector in `graph.py`.
3. Panel and launcher UI to toggle groups; presets such as `hands+feet`, `face-min`, `foot`.
4. Normalisation per subgraph: the origin and scale must come from nodes inside the selection (for example, the hip for a leg chain), not the whole body.

## Open questions

- Is the combined subgraph one field, or one field per group?
- How should scale be chosen when the selection excludes the torso?

**Observable.** Selecting a subgraph changes only the nodes that inject into the field, shown in the graph view; presets reload identically.

## Findings (2026-12-23, Cairn)

Status: selectors implemented in `interface/graph.py` and tested on synthetic landmarks; not wired into the app.

- **API.** `Selection(name, skeleton, spec, anchor=None)`; `spec` items are a group name, `("chain", start, end)` or `("nodes", name, ...)`. `.mask()` gives m_sel (N,), `.nodes()` the indices, `.normalise(X, m)` returns `(Xn, m_eff)` in the input layout, so it works on (N, 3) and on slots (S, N, 3) alike. `effective_mask(m, selection)` is m * m_sel. `SELECTIONS` holds presets `hands+feet`, `face-min`, `face-full`, `foot`, `leg-to-hip`, `hand-torso`; `save_presets` / `load_presets` write and read them as JSON (round trip tested).
- **Groups** for `mp_pose33`: `face.min` (nose, eyes), `face.full` (nodes 0-10), `torso`, `shoulders`, `arm.*`, `hand.*`, `foot.*` (ankle, heel, foot index), `leg.to_hip.*`, plus the both-sides names `hand`, `foot`, `arm`, `leg.to_hip`. `hand21` has `hand`, `fingertips`, `palm`. `chain(skeleton, a, b)` is the shortest edge path (ankle to hip passes the knee).
- **Normalisation** comes from nodes inside the selection: with `anchor` (two node names) the origin is their midpoint and the unit their distance (foot: heel to foot index; face: eye to eye; leg: hip to ankle); without it, the centroid and RMS spread of the visible selected nodes. A frame or slot with an unseen anchor or fewer than two visible selected nodes is masked like an empty slot. Nodes outside the selection do not change the result (tested).
- **Open questions answered provisionally:** scale without a torso comes from the anchor pair or the selection's own spread, so it is relative to the selection, not the body: a foot and a hand are not on a common metric unless they share one anchor. One field or one per group is not decided here.
- **Not covered:** the 478-point face mesh and per-hand slots are outside `mp_pose33`; the face groups use the 11 pose face nodes. A hand-only preset needs `HandNormaliser` (image-based), not `Selection.normalise`.
- **For the panel:** toggle = add or remove a group name in `spec` and rebuild the mask; a preset is a `Selection`; persist with `save_presets`.

## Wired into the app (2026-12-23, ux-testbench)

- `uv run kinetic --preset people --select hands+feet` (no camera) or `--preset hands+feet|face-min|foot` (webcam body); `--select NAME` works with any pose input, `all` clears it. Hand and face inputs have their own normalisers and ignore it.
- Panel rows `select` (cycle presets, shows `custom` after a toggle), `group` (cycle the node group) and `use_group` (add or remove it). Commands `:select NAME`, `:group NAME` (toggle). The last custom selection is saved in `data/kinetic_settings.json` and reloaded.
- Multi-person pose uses `Selection.normalise` (re-anchored on the selection); single-person avatar and replay inputs only mask the already shoulder-normalised nodes, so their origin stays at the shoulders.
- The graph view draws unselected nodes and bones dim grey and selected nodes by visibility. A selection with fewer than two visible nodes empties the slot (TRACKING LOST).
- Unverified: real camera with feet or face in view.
