---
parent: research/kinetic-interface
nav: "7.19 Hexagonal cell substrate (2D)"
status: proposed
owner: Helm (coordination); Cairn (substrate), Moss (app), Vernier (evaluation)
issue: 25
date: 2026-12-24
---

# WP7.19: Hexagonal cell substrate in 2D

Issue [#25](https://github.com/EternalGoldenBraid/KineticComputing/issues/25). Proposal from Nicklas, 2026-12-24. Nothing here is implemented.

**Idea.** The destination is spelling with body gestures: telling the sphere which cells (tokens) to visit. A cell lattice gives the sphere natural places to stop, so a guess of where it will stop becomes a distribution over tokens. The cue becomes a cell that the user guides the sphere to.

**Constraints for now.** Planar (2D) only: the depth is dropped. The current planar slice (see [7.18](/work-packages/wp7-18-predictive-wind-dialogue)) becomes the working domain. The wind transition is unchanged.

## Proposal

```text
cells     hexagonal lattice, axial coordinates, radius R (R = 3 gives 37 cells), spacing a
U(r)      lattice potential, minima at cell centres c_i: U = -depth · Σ_i exp(-|r - c_i|² / 2w²)
force     sphere:  m r'' = F_wind(r) - ∇U(r) - γ r'
p(cell)   mass of the stop-point distribution inside each hexagon (Voronoi cell of c_i)
```

- A "simple 2D density" of wells at the cell centres is part of the substrate. It does not depend on the cue, so it does not pull the sphere to the target. The wind from the body still has to push the sphere over the barrier between cells.
- Hexagons: six equidistant neighbours and no diagonal bias, so an isotropic wind meets no preferred direction.
- The stop-point distribution comes from the coast path (and later the predicted path): its mean and covariance are propagated as a Gaussian, so `p(cell)` is the Gaussian mass in each hexagon, without sampling.
- Depth `depth` and width `w` set the trade-off between freedom and snapping. They are parameters to look at, not to tune against the cue.

## Work split

1. **Substrate (Cairn):** hexagonal geometry (axial coordinates, cell assignment), the lattice potential and force, the Gaussian `p(cell)`, tests. Planar wind as the default in `wind_tpc`.
2. **App (Moss):** 2D mode by default (the depth is not drawn or simulated); draw the hex grid with cell labels; the cue sits in a cell; draw `p(cell)` as cell shading with the likeliest cell highlighted, using the coast and predicted stop points.
3. **Evaluation (Vernier):** a synthetic user steering the sphere to a cue cell; stop-cell prediction accuracy and calibration (log loss) of `p(cell)` against coast; the effect of depth on acquisition; a short synthetic spelling sequence.

## Substrate

Status: implemented as a proposal, 2026-12-24 (Cairn). `src/kineticcomputing/interface/hexcell.py`, tests in `tests/test_hexcell.py`. Nothing reads a cue.

- **Geometry.** `HexLattice(R=3, a=0.3, depth=0.0, w=None, labels=None)`: axial `(q, s)` with `max(|q|, |s|, |q+s|) <= R` (37 cells), centres `a (q + s/2, sqrt(3)/2 s)`, `neighbours(i)` (six inside, fewer at the edge), `cell_of(r)` (nearest centre, so points outside belong to the nearest edge cell), `label(i)`. The default `a = 0.3` keeps the outer centres at 0.9 inside the unit cube.
- **Wells (a switch).** `potential(r)`, `force(r)` = `-grad U` analytic (a 2D or 3D input; the z component stays 0). `depth = 0` is off: `force` is zero and `predict.step` / `predict.rollout(..., lattice=L)` return the identical arrays (tested with `array_equal`). `w` defaults to `a/4`. The wind still has to climb the barrier: `barrier()` is `U(midpoint) - U(centre)` between neighbours, 0.73 `depth` at the defaults and `depth (1 - 2 exp(-a^2/8w^2))` for well-separated wells (tested). A still sphere released near a centre settles at it (tested). Edge cells feel a net inward pull, since they lack outer neighbours.
- **`cell_probabilities(L, mean, cov)`.** Gaussian mass in each hexagon without sampling: a midpoint grid (161 x 161 nodes over +-6 sigma) of the whitened Gaussian, each node assigned to a cell. Sums to 1, error is of the order of the node spacing, independent of scale. Tested against brute-force grid integration (1500 x 1500) to under 0.01 per cell for three means and covariances, and for the degenerate and far-outside limits.
- **Stop point.** `stop_cell_probabilities(L, m0, P0, theta, h, dt)` coasts the Gaussian state of `predict.rollout` (zero drive, with the well force when `depth > 0`) and returns `p(cell)` of the position at step `h`. `predict.step`, `jacobian` and `rollout` gained an optional `lattice=` argument; behaviour without it is unchanged.
- **Planar domain.** `wind_tpc` already works on the planar slice (`(2, n, n, 2)`) by default; nothing changed there. The sphere in `physics.Sphere` is still 3D: the app adds `L.force(r)` (z = 0) to the force it passes to `Sphere.step`.
- **Not done / open.** The mean and covariance are propagated as a Gaussian, so a stop point near a well is not bimodal in this readout even when the wells are on (the linearisation passes through the force once per step). Whether that matters is a question for the evaluation. Depth and width are parameters to look at, not tuned.

Reproduce: `uv run pytest tests/test_hexcell.py`.

## App

*Implemented 2026-12-24 (Moss). Synthetic demos only; not tried with a person.*

![Plane mode: hexagonal cells, cue cell (amber outline), coast stop (sage) and predicted stop (amber inner cell), synthetic avatar](/ui/plane-cells.png)

- **2D is the default** (`--plane`); `--volume` keeps the earlier 3D cube and physics. In plane mode the app zeroes the z force and keeps the sphere at z = 0 after every step (`Sphere` itself is unchanged); the views are orthographic with no floor, shadow or size cue, and the field slice is z = 0. Limits, stated before any physics rewrite: the flux grid is still the 3D one (the z-coupling of its Laplacian and the z motion of nodes still act on the slice), the z component of the force is dropped, and the TPC forecast embeds its planar field along z.
- **Cells**: Cairn's `hexcell.HexLattice`, R = 3 (37 cells), spacing 0.28 cube half-sides; labels A–Z plus `SPC DEL ENT . , ? ! ' - 1 2 3`, or `--cell-labels abc` / `a,b,SPC`. Cue = an amber-outlined cell; the sphere's cell has a bone outline. The trial is acquired when the sphere stays in the cue cell for `hold_time`; `cue_radius` is unused in plane mode.
- **Stop-point guess**: `:cells on|off|coast|predict|both` (`--cells`, panel row `cells`). Coast p(cell) fills the hexagon sage; the predicted p(cell) fills a smaller inner hexagon amber; the likeliest cell of each is outlined and named in the legend. p(cell) is the Gaussian mass at the end of the 1 s rolled path (the TPC path has no covariance, so a fixed isotropic spread of 0.08 is used; the stub predictor's tube is used when present). It does not use `predict.stop_cell_probabilities` yet, and it does not use the cue.
- **Wells**: `:wells DEPTH [W]`, `--well-depth`, panel rows `depth` and `w`. Depth 0 (default) is readout only and the trajectory is bit-identical (tested); above 0 `HexLattice.force` is added in x, y. The predicted and coast paths do not include the well force, so with wells on they show the free motion.
- **Logs** (same schema plus fields): trial log gains `cue_cell`, `sphere_cell`, `p_top3` = {`coast`, `predicted`} lists of [cell, label, p], and `model` (predictor status). Wind log gains `sphere_cell`, `cue_cell` (evaluation only, never a predictor input) and `p_top3`.
- **Reproduce** (camera-free): `uv run kinetic --headless --preset avatar --trials 3 --predict coast --well-depth 0.5 --seconds 9 --shots 6 --size 1440x900 --out data/demo`; live: `uv run kinetic --preset avatar`, then `:cells both`, `:wells 0.5`. Tests: `uv run pytest tests/test_cells.py`.
- **Not verified**: a real keyboard or camera, whether the cell labels are the right arrangement for spelling (they follow the axial order), and whether the guess is intelligible live.

## Out of scope

Language priors over cell sequences (the next step, see [kinetic typing](/work-packages/wp7-4-adaptive-kinetic-typing)), autonomous sphere action, graph-wave substrates ([#23](https://github.com/EternalGoldenBraid/KineticComputing/issues/23)). No cue input to the predictor.

## Open questions

- Cell count and labels: 37 hexagons for a small alphabet plus controls, or fewer?
- Wells as a potential (sphere snaps to cells), or as a density only used for reading out the guess (no change to the physics)? The first changes the dynamics; the second is purely a readout. Start with the readout and add the wells as a switch.
- Commit rule for a visited cell (dwell, or leave through a neighbour).
