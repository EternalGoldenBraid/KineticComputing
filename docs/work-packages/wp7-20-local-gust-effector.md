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

Status: implemented as a proposal, 2026-12-24 (Cairn), for the one-pointer version above. `src/kineticcomputing/interface/gust.py`, tests in `tests/test_gust.py`. No cue anywhere.

**Decision proposed: the wave substrate stays as the carrier; the gust replaces its node injection.** `set_flux_drive` writes `G(r) = K(|r - p|) u gain` on the plane grid as `flux.drive` (the same on every z layer, no z component) instead of the Gaussian injection of `Flux._set_drive`; the unchanged `Flux.step` turns it into `F, P` and the sphere samples `F` as before. It adds no state, the planar `wind_tpc.Substrate` is the same law, and the inertia and decay of the wind stay. The alternative, `gust_force`, is the instantaneous push on the sphere with no carrier (no lag, no memory); it is there for comparison.

**Limit.** With `shaped=True` (the dead zone and saturation of `Flux.shape` applied to `G`, the default of the hook) and `gain = 1`, `ell -> infinity` is the drive of the uniform substrate for `v_mean = u`. Tested through the real `Flux`: a spatial `Flux` with the gust drive at `ell = 1e9` matches `Flux(substrate="uniform")` (grid equal to `p`, and `force` equal) after 2 s to 1e-9. `gust` and `gust_force` are unshaped by default, as in the proposal. Depth-0 wells add exactly nothing (tested, `array_equal`). Difference from the old spatial field: that one sums per-node shaped injections scaled by `inject`; the gust has one pointer.

**API.**

```text
pointer(nodes_pos, weights=None, ok=None) -> p                    weighted mean position, None if no weight
gust(r, p, u, ell, gain=1.0, mode="source", shaped=False)         G at points r (..., 2)
gust_force(r, p, u, ell, gain=1.0, mode="source") -> (3,)         direct push, z = 0
set_flux_drive(flux, p, u, ell, gain=1.0, mode="source", shaped=True)   hook: after Flux.observe, before Flux.step; p=None: no drive
PointerTracker(smooth=0)(nodes_pos, weights, ok, t) -> (p, u)     u = dp/dt by finite difference
```

`mode="sink"` (force toward `p`) raises `NotImplementedError`: the switch is there, the mode is not. Positions are in the sphere's plane coordinates (cube half-sides, as `flux.nodes`). `ell` and `gain` are free parameters, not tuned here.

**What the predictor sees.** The planar carrier state `s = (F, P)` (`slice_state(flux)`): causal, cue free, and local where the gust acted. Open: the `WindTPC` basis is 3 x 3 to 5 x 5 Gaussians of width 0.6, which cannot resolve a gust with `ell` below about 0.3; its forecast may need a finer basis. Nothing has been run with a person or a synthetic steering user, so which `ell` makes steering feasible is open.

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

Implemented by Moss, 2026-12-24. `uv run kinetic --preset avatar --trials 2 --reach 0.4` (or `:reach 0.4`, the `reach` panel row, `:reach off`) switches the app from the global flux to the local gust: `gust.PointerTracker` takes the pointer p (weighted mean of the selected, visible nodes in `Flux.nodes` cube coordinates, so the mirror and the selection apply) and its velocity u once per frame, and `gust.set_flux_drive(flux, p, u, ℓ)` writes the drive between `Flux.observe` and `Flux.step` (the spatial carrier is forced on). One amber marker shows p, one soft disc has radius ℓ, and a line to the sphere is amber inside the reach and dim with "move closer" outside. `:reach off` or `reach 0` restores the global flux (default). The trial log carries `reach` and `pointer: {p, u}` per frame. With the default selection (all 33 nodes) p is the body centroid; pick a hand with `:select hands+feet` or a group to get a fingertip-like pointer. u is in cube units per second (0.9 × shoulder widths), so the dead zone acts slightly differently than in `Flux`. Only mode "source" exists. Synthetic screenshot (all nodes selected, so p sits low): `docs/public/ui/plane-pointer.png`.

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
