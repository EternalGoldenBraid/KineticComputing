---
parent: research/kinetic-interface
nav: "7.16 Subgraph selection and presets"
status: proposed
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
