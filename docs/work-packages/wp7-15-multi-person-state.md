---
parent: research/kinetic-interface
nav: "7.15 Multi-person as native state"
status: proposed
owner: Cairn (adaptive-subgraph)
issue: 20
date: 2026-12-23
---

# WP7.15: Multi-person as native state

Issue [#20](https://github.com/EternalGoldenBraid/KineticComputing/issues/20). Proposal from Nicklas, 2026-12-23. Nothing here is implemented or validated.

**Idea.** The number of people in the frame is part of the system's state, not a special case. The state is a fixed-capacity tensor with a presence mask, and the graph's adjacency follows the mask. When one person is in, the preallocated tensor is partly empty. When another steps in, their visible parts fill more of it.

## Representation (proposal)

```text
X[s, n, :]   position of node n of slot s        (S slots x N nodes x 3, preallocated)
m[s, n]      presence/visibility mask in [0, 1]  (0 = empty slot or unseen node)
A            block-diagonal adjacency: skeleton edges inside a slot, none across slots
```

- Flux and the graph view already weigh nodes by visibility; they run over `X` with weights `m` and need no multi-person branch. An empty slot has `m = 0`, so it injects nothing.
- Capacity `S` is fixed (for example 2 or 4 people), so memory and compute are bounded. More people than slots are dropped or ranked, and that limit is explicit.
- Hands fit the same scheme: slots of 21 nodes each, per person or free-standing. This also covers the multi-hand follow-up from [7.6](/work-packages/wp7-6-hand-pose-benchmark).

## Work needed

1. *Detector side.* Ask the backend for several detections (MediaPipe supports multiple poses and hands) and report how many it found.
2. *Slot assignment.* Keep identity across frames: match new detections to occupied slots by distance (and handedness for hands); free a slot after a timeout. Per-slot filter state (One-Euro) resets when a slot is reassigned.
3. *Core.* Make the flux input take `(X, m)` instead of a single node list. Single person is the case `S = 1` or one filled slot.

## Open questions and risks

- Identity swaps when people cross or occlude each other; the slot-to-person mapping is not guaranteed.
- Cross-person interaction: should person A's nodes influence B's field region? Block-diagonal adjacency says no coupling in the graph, but both inject into one shared field. Whose motion should control the sphere is a design question for Nicklas.
- The camera and pose detector cost grows with the number of people.

**Observable.** Field and sphere behaviour as a second person enters and leaves, with no branch in the code path; slot swap rate on a recorded crossing.
