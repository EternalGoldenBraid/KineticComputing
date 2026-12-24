---
parent: research/kinetic-interface
nav: "7.20 Local gust effector"
status: proposed
owner: Helm (coordination); Cairn (model), Moss (app), Vernier (evaluation)
issue: 26
date: 2026-12-24
---

# WP7.20: Local gust effector

Issue [#26](https://github.com/EternalGoldenBraid/KineticComputing/issues/26). Proposal from Nicklas, 2026-12-24. Nothing here is implemented.

**Observation.** Steering the sphere to a cell is very hard ([7.19](/work-packages/wp7-19-hex-cell-substrate)). The flux effector is global: every body node drives the whole substrate, and the sphere reads the field at its own position. A slow global wind can only nudge.

**Image.** Wind seen from a window, used to move a squirrel from one branch to another. A local gust requires the user to move with the squirrel, and allows it: where the hand is relative to the sphere decides the push.

## Proposal

```text
coarsen   G_k: the skeleton graph coarsened by a factor k (nearest-neighbour pooling of nodes by graph distance); k = 1 keeps every node
pointer   p_j = Σ_{n ∈ cluster j} w_n r_n / Σ w_n      one pointer per cluster, u_j its velocity
gust      G(r) = Σ_j K(|r − p_j|) · u_j · gain          each pointer is a source of force
sphere    m r'' = G(r) − ∇U(r) − γ r'
```

**Knob: the downsample factor k**, not a distance. Example on a 4×4 grid graph: k = 1 gives 16 pointers, one coarsening step gives a 2×2 grid (4 pointers), and only the coarsest level gives a single pointer. Likewise on the body, the two hands merge into one pointer only at the coarsest level; before that each hand (and each finger group) is its own pointer.

The earlier version (one weighted mean of all selected nodes, knob ℓ) was wrong: it collapses both hands into one point. Superseded 2026-12-24 by Nicklas.

A later variant makes a pointer a sink: the force points toward p_j instead of along u_j (not in scope now).

The nodes and weights come from the existing `Selection`. Body and sphere must share the plane coordinates, so the user can see where to move.

## Model

Status: implemented as a proposal, 2026-12-24 (Cairn), for the coarsened-graph version above. `src/kineticcomputing/interface/gust.py`, tests in `tests/test_gust.py`. No cue anywhere.

**Decision proposed: the wave substrate stays as the carrier; the gust replaces its node injection.** `set_flux_drive` writes `G(r) = sum_j K(|r - p_j|) u_j gain` on the plane grid as `flux.drive` (the same on every z layer, no z component); the unchanged `Flux.step` turns it into `F, P` and the sphere samples `F` as before. No new state, the planar `wind_tpc.Substrate` is the same law, and the inertia and decay of the wind stay. `gust_force` is the instantaneous push with no carrier (no lag, no memory), kept for comparison.

**Coarsening: repeated heavy-edge matching, not fixed anatomical levels.** `coarsen(graph, level)` merges, per level, each cluster with its neighbour sharing the most edges (ties: lowest id), so a level roughly halves the count; level 0 keeps every node, the top level is one pointer. Why matching: it needs only the graph, so the same code serves a grid, `hand21`, `mp_pose33`, any `Selection` (induced subgraph) and several slots (`block_adjacency`). Test on the 4 x 4 grid: 16, 8 (row pairs), 4 (the 2 x 2 blocks of the example, level 2), 2, 1; with `rounds=2` per level it is 16, 4, 1. Components that do not touch (two hands without a torso) never merge by matching; they are joined only when nothing else can merge, the top level, so two hands are two pointers at every level below the top (tested). Matching is mirror symmetric (`mirror_of`, left_X to right_X by name; a merge is applied together with its mirror image, so left and right clusters are always mirror images; found necessary, see Symmetry). Limits, found by looking at `mp_pose33`: (1) a cluster that is not its own mirror image can merge into a mirror-invariant one only together with its image, so the level count falls in steps (33, 22, 17, 15, 13, 11, 1 on the full body); (2) on the full body graph the hands can join through the torso before the top level; (3) the face landmarks have no edges and stay single until the top. If symmetric, named clusters are wanted (hand, forearm, upper arm, torso), fixed anatomical levels would be the better choice for the body; they cost a hand-written table per skeleton. Not built.

**Pointers.** `p_j` is the weighted mean of the cluster's nodes (Selection weights, `ok` mask); `u_j` is the weighted mean of the finite-difference node velocities over nodes seen in both frames (equal to `dp_j/dt` while the set of seen nodes is constant, and no jerk when a node drops out). Clusters without weight give no pointer.

**Limit and checks.** With one pointer, `ell -> infinity`, `shaped=True` and `gain = 1`, the drive is that of a uniform flux with `v_mean = u` (tested through the real `Flux`, 1e-9 after 2 s). At the top level `coarsen` gives one cluster and `MultiPointerTracker` reproduces the single `PointerTracker` result (tested: `p`, `u` and the shaped gust). Depth-0 wells add exactly nothing.

**API.**

```text
coarsen(graph, level=0, nodes=None, rounds=1) -> (labels, n_clusters)   labels over all graph nodes, -1 = not selected
top_level(graph, nodes=None, rounds=1) -> int                          level with one pointer
pointers(nodes_pos, weights, ok, labels) -> (P (J, 2), ids)             cluster pointers with weight, and their cluster indices
MultiPointerTracker(labels, smooth=0)(nodes_pos, weights, ok, t) -> (P, U); .ids
gust(r, p, u, ell, gain=1.0, mode="source", shaped=False)               p, u: one pointer (2,) or arrays (J, 2)
gust_force(r, p, u, ell, gain=1.0, mode="source") -> (3,)
set_flux_drive(flux, p, u, ell, gain=1.0, mode="source", shaped=True)   after Flux.observe, before Flux.step; empty p: no drive
pointer(...), PointerTracker(...)                                       the single-pointer forms, unchanged
```

`graph` is a `Skeleton` or an adjacency matrix. `mode="sink"` raises `NotImplementedError`. `ell` is a fixed constant here (open: scale it with the cluster extent). Which level steers best is open (Vernier).

**What the predictor sees.** The planar carrier state `s = (F, P)`: causal, cue free, local where the gusts acted. Open: the `WindTPC` basis (3 x 3 to 5 x 5 Gaussians, width 0.6) cannot resolve a gust with `ell` below about 0.3.

Reproduce: `uv run pytest tests/test_gust.py`.

## Questions

- Which coarsening level k makes steering feasible? The kernel size ℓ is fixed for now; whether it should scale with the cluster extent is open.
- How is the coarsening built: repeated nearest-neighbour (heavy-edge) matching on the skeleton graph, or fixed anatomical levels (finger → hand → arm → body)?
- Does the local gust replace the flux field or sit beside it (the wave substrate as the carrier of the gust)?
- Does the predictor ([7.18](/work-packages/wp7-18-predictive-wind-dialogue)) still see a meaningful wind state?

## Work split

- **Cairn:** the gust model, built on the planar substrate. Revised 2026-12-24: graph coarsening by factor k (`coarsen(graph, k)` → clusters), one pointer per cluster, gust = sum of kernels; k at the coarsest level reduces to the one-pointer version; tests.
- **Moss:** a pointer mode in the app. Revised: the knob is the downsample factor (`:coarsen k`); draw every pointer with its disc and its cluster of nodes in the graph view; log pointers and k.
- **Vernier:** the synthetic user steers with a hand that must approach the sphere; compare acquisition at several k against the current global wind (results below are for the one-pointer version).

## App (local gust)

Implemented by Moss, 2026-12-24, revised the same day. `uv run kinetic --preset avatar --select hands+feet --coarsen 3` (or `:coarsen off|0..4|top`, the `coarsen` panel row) switches the app from the global flux to local gusts: the selected graph is coarsened by that many levels (`gust.coarsen`, nearest-neighbour matching), one pointer per cluster (`gust.MultiPointerTracker`, weighted mean of the cluster's visible nodes in `Flux.nodes` cube coordinates), and `gust.set_flux_drive(flux, P, U, ℓ)` writes the drive between `Flux.observe` and `Flux.step`. ℓ is the dev constant `POINTER_ELL` = 0.4, not user-facing. One marker and soft disc per pointer, tinted by cluster, and the graph view rings nodes in the same colours; a line from the nearest pointer to the sphere is amber inside the reach. `off` is the global flux (default); `top` is one pointer. The trial log carries `reach` and `pointer: {p (J,2), u (J,2), level}`. Body clusters (synthetic): with all 33 nodes the count goes 33, 22, 17, 15, 13, 11 and only reaches 1 at level 6; with `hands+feet` the hands stay separate and mirror-symmetric until the top. Face meshes keep the global flux. Only mode "source" exists. Screenshot: `docs/public/ui/coarsen-hands-feet.png`.

![Local gust, synthetic avatar, p = centroid of all nodes](/ui/plane-pointer.png)

## Synthetic evaluation

*2026-12-24 (Vernier). Synthetic pointer user, 5 seeds × 30 reach cues per condition, no person, no camera. **Finding** = measured here; **hypothesis** = not tested.*

**Setup.** The WP7.19 lattice (37 cells, spacing 0.25) and commit rule (0.4 s in one cell below 0.12 half-sides/s). The user (`cell_user.PointerUser`) moves one pointer p in the plane and sees the sphere with 0.15 s delay and noise. It predicts the sphere's rest point (position plus v/γ), stops when that is within 0.07 of the cue cell centre, otherwise pushes along the line to the cue at a speed proportional to the error, and first approaches to within reach if the pointer is out of it. The gust is `gust.py` (Cairn): `G = K(|r − p|) u gain`, ℓ from 0.08 to 1.0 and global (ℓ = ∞). Two drives: **direct** = `gust_force` (gain 1.5, no carrier); **carrier** = `set_flux_drive` into the unchanged `Flux` (the wave substrate, shaped). The user knows the sphere's drag but not the carrier's memory.

<iframe src="/cells/gust.html" style="width:100%;height:660px;border:0;background:#111418" title="Gust reach sweep"></iframe>

| Reach ℓ | Direct, wells off: right cell | time (s) | Direct, depth 0.1: right cell | time (s) | Carrier, wells off: right cell | Carrier, depth 0.1: right cell |
|---|---|---|---|---|---|---|
| 0.08 | 0.09 ± 0.07 | 2.3 ± 1.5 | 0.03 ± 0.02 | 6.0 | 0.13 ± 0.05 | 0.03 ± 0.02 |
| 0.15 | 0.14 ± 0.07 | 2.8 ± 0.9 | 0.09 ± 0.06 | 3.7 ± 1.4 | 0.09 ± 0.03 | 0.07 ± 0.06 |
| 0.3 | 0.15 ± 0.06 | 1.95 ± 0.45 | 0.11 ± 0.05 | 2.9 ± 0.6 | 0.01 ± 0.02 | 0.03 ± 0.02 |
| 0.5 | 0.47 ± 0.19 | 2.2 ± 0.2 | 0.33 ± 0.07 | 2.7 ± 0.3 | 0.07 ± 0.07 | 0.06 ± 0.05 |
| 1.0 | 1.00 ± 0.00 | 2.1 ± 0.1 | 1.00 ± 0.00 | 2.6 ± 0.1 | 0.04 ± 0.04 | 0.01 ± 0.02 |
| global | 1.00 ± 0.00 | 2.1 ± 0.1 | 1.00 ± 0.00 | 2.5 ± 0.1 | 0.01 ± 0.02 | 0.01 ± 0.01 |

For reference, the WP7.19 flux user (global wind through the substrate, a different and weaker user) reached the right cell 0.39 ± 0.06 (wells off) and 0.41 ± 0.06 (depth 0.1). Neighbour crossings stay near 0 for the direct drive (the sphere is pushed to one place and stops); they are 7 to 10 per cue for the carrier at ℓ ≥ 1.

- **Finding (direct push).** Acquisition rises steeply with reach: near 0.1 to 0.15 for ℓ ≤ 0.3 (about one cell spacing), 0.47 at 0.5, and 1.00 for ℓ ≥ 1. Short reach fails mostly by timeout: the pointer's push is over before the sphere has travelled to the cue. Depth 0.1 lowers the rate and slows commits at every reach below 1; wells did not help here either.
- **Finding (carrier).** With this user the wave carrier does not steer at any reach (right cell ≤ 0.13), and a global or ℓ = 1 gust is worst (0.01 to 0.04, about 8 neighbour crossings per cue): the substrate keeps its momentum after the pointer stops and the user, who assumes an instant push, cannot stop it. Local reach reduces the crossings (0.1 to 1.7 for ℓ ≤ 0.5) but does not give acquisition. This reproduces the WP7.19 observation that the global wind can only nudge.
- **Not shown.** A user that models the carrier (taps, counter-gusts) may do much better; I did not build one, so the carrier result is "this user cannot", not "the carrier cannot". The direct push is an idealised ceiling (exact drag, no wave memory). One cue per session at a time, no hand-on-body constraint on the pointer's range, and the predictor (7.18) was not run on the gust state.
- **Hypothesis.** Reach of about two cell spacings or more is needed for a pointer to steer; smaller reach needs repeated taps, which this user does not do.

Reproduce (about 3 min): `uv run python -m kineticcomputing.interface.cell_gust_eval --out docs/public/cells --seeds 5`, then `uv run python -m kineticcomputing.interface.cell_plots docs/public/cells/gust.json docs/public/cells`; one session: `uv run python -m kineticcomputing.interface.cell_user --ell 0.5 --depth 0.1 --drive direct`; tests: `uv run pytest tests/test_cell_eval.py`.

## Symmetry check (2026-12-25, synthetic)

Question (Helm): both hands moved in opposite directions, the sphere at the centre, yet a net force was felt. Script: `uv run python -m kineticcomputing.interface.gust_symmetry` (`src/kineticcomputing/interface/gust_symmetry.py`). Setup: 14 nodes (shoulders, elbows, wrists, fingers, hips), mirror-opposite sinusoids (0.5 Hz, amplitude 0.15), real `Flux` defaults, 30 fps, 4 s. Metric: max |Fx| at the centre / peak |F| in the field. Dropout rows are mean±SD over n = 4 seeds; amplitude rows are deterministic.

Hypothesis H1: with exactly symmetric input the pipeline gives zero net force. Result: yes, about 1e-16 (rounding) for the flux's own per-node injection, for the gust at every level and with `mirror=True`. The flux has no hidden asymmetry. The one real asymmetry was the old order-dependent clustering (net 0.7 of peak at two coarse levels of this selection), now fixed by the symmetric matching; regression-tested. At the top level (one pointer) opposite hands cancel in the mean: zero drive.

Hypothesis H2: imbalance between the hands, not the model, produces the felt force.

| case | flux | L0 (14) | L1 (8) | L2 (5) | L3 (3) |
| --- | --- | --- | --- | --- | --- |
| right amplitude x0.8 | 0.043 | 0.062 | 0.107 | 0.108 | 0.157 |
| right amplitude x0.6 | 0.135 | 0.202 | 0.209 | 0.197 | 0.264 |
| right amplitude x0.5 | 0.203 | 0.252 | 0.239 | 0.232 | 0.330 |
| right hand lost, p = 0.1 per frame | 0.140±0.046 | 0.214±0.075 | 0.188±0.065 | 0.166±0.057 | 0.246±0.087 |
| right hand lost, p = 0.3 per frame | 0.296±0.027 | 0.458±0.097 | 0.390±0.073 | 0.334±0.059 | 0.473±0.064 |
| right nodes lost singly, p = 0.1 | 0.120±0.028 | 0.117±0.035 | 0.076±0.033 | 0.062±0.017 | 0.181±0.049 |
| right nodes lost singly, p = 0.3 | 0.246±0.023 | 0.266±0.050 | 0.182±0.037 | 0.127±0.024 | 0.377±0.028 |

Reading: a 20 % amplitude imbalance or a 10 % chance of losing a hand for one frame already gives a net force of 4 to 20 % of the field peak; the gust is 1.2 to 2 times as sensitive as the flux. Whole-hand dropouts hurt most; node-wise losses are absorbed by coarse clusters. Likely causes of the felt force: unequal hand amplitudes and tracking dropouts. For slow motion (peak speed 0.06, near the dead zone) the flux imbalance for a 0.8 amplitude ratio grows to 0.18 against 0.09 for the gust (single run). `MultiPointerTracker(hold=...)` keeps a pointer that just lost all its nodes at its last position and velocity: with hold 0.1 s the hand-dropout net at L1 falls from 0.185±0.064 to 0.099±0.040 (p = 0.1) and from 0.384±0.073 to 0.295±0.090 (p = 0.3). Default is off. Caveat: scripted data, not real hands. The default "hand-torso" selection in the app is the right hand only, which is itself asymmetric.

## Anatomical levels (2026-12-25)

`coarsen_anatomical(skeleton, level, nodes=None)` returns `(labels, n)` like `coarsen` (-1 for unselected nodes; clusters without a selected node vanish), so `:coarsen anat <level>` can switch. Fixed name tables per skeleton (`mp_pose33`, `hand21`), left/right always in pairs. Cluster counts on the full body: 33, 24, 10, 6, 3, 1.

| level | mp_pose33 clusters |
| --- | --- |
| 1 | nose; mouth; eyes L, R; ears L, R; thumb L, R; pinky+index L, R; heel+toe L, R; every other node single |
| 2 | head (11 face nodes); torso (shoulders+hips); hand L, R (wrist+fingers); foot L, R (ankle+heel+toe); elbow L, R; knee L, R |
| 3 | head; torso; arm L, R (elbow+hand); leg L, R (knee+foot) |
| 4 | left side (arm+leg); right side; centre (head+torso) |
| 5 | one pointer |

hand21: 21, 11 (finger halves), 6 (five fingers, wrist), 2 (thumb | rest+wrist), 1. The hands stay separate until the top level (tested), the top equals the one-pointer result, cluster sizes of left and right are equal, and level 4 keeps head and torso as one centre cluster so that symmetric motion of the two sides cancels only at the top. Proposal: the tables are a judgement (forearm and shank are not separate clusters because the skeleton has no node between elbow and wrist, knee and ankle).

