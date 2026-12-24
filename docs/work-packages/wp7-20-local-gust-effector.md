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
pointer   p = Σ_n w_n r_n / Σ_n w_n        weighted mean of the selected node positions (weights w_n = selection weights)
          u = velocity of p
gust      G(r) = K(|r − p|) · u · gain      the pointer is the source of the force
kernel    K(d) = exp(−d² / 2ℓ²)              one scalar knob: the size ℓ (ℓ → ∞ recovers a global wind)
sphere    m r'' = G(r) − ∇U(r) − γ r'
```

One pointer, one knob. A later variant makes the pointer a sink: the force points toward p instead of along u (not in scope now).

The nodes and weights come from the existing `Selection` (a hand, a fingertip or the whole body all work). Body and sphere must share the plane coordinates, so the user can see where to move.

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

- Which reach ℓ makes steering feasible, with a hand near the sphere and not across the screen?
- Does the local gust replace the flux field or sit beside it (the wave substrate as the carrier of the gust)?
- Does the predictor ([7.18](/work-packages/wp7-18-predictive-wind-dialogue)) still see a meaningful wind state?

## Work split

- **Cairn:** the gust model with reach ℓ, built on the planar substrate, with ℓ → ∞ matching the current wind; tests.
- **Moss:** a pointer mode in the app (`:reach ℓ`, show the reach as a soft disc around the pointer node and the sphere), same logs plus ℓ.
- **Vernier:** the synthetic user steers with a hand that must approach the sphere; compare acquisition at several ℓ against the current global wind.

## App (pointer mode, view only)

Implemented by Moss, 2026-12-24, ahead of the gust model. `uv run kinetic --preset avatar --reach 0.4` (or `:reach 0.4`, the `reach` panel row, `:reach off`) shows the pointer nodes the substrate is driven at (`Flux.nodes`, already restricted by the selection), a soft amber disc of radius ℓ around the two nearest the sphere, and a line to the sphere labelled with the distance (dim and "move closer" outside ℓ). Pointer nodes and sphere use the same cube coordinates and mirror handling as the force, so the hand is drawn where it acts. ℓ is logged as `reach` in the trial log (null = global flux). The default stays the global flux; the physics ignores ℓ until the gust model is wired. Synthetic screenshot: `docs/public/ui/plane-pointer.png`.

![Pointer mode, synthetic avatar](/ui/plane-pointer.png)
