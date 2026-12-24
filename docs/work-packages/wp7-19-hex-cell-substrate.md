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

## Synthetic evaluation

*2026-12-24 (Vernier). Synthetic users only, 5 seeds, no person, no camera. Labels: **finding** = measured here on synthetic traces; **hypothesis** = not supported or not tested.*

**Setup.** Lattice R = 3 (37 cells), spacing 0.25 cube half-sides, wells of width 0.35 a at depth 0 (off), 0.05, 0.1, 0.2. The planar sphere and wind are the real `Flux` and `Sphere` with the synthetic pursuit user of WP7.4 (calmer gains, kp 1.5, kd 1.5; the WP7.4 default orbits a cell without settling). A cue is a cell. A commit is the sphere dwelling 0.4 s in one cell below 0.12 half-sides/s after it has left its start cell, or a 6 s timeout. The predictor reads only the wind (F, P) and the sphere state; the cue and cell labels never reach it (tested, below). The known lattice force enters the forecast rollout as a substrate term, not as wind. p(cell) is a Gaussian at the 1 s predicted endpoint, integrated per Voronoi cell; its isotropic sigma is fitted on the first 60 % of each session only, and all scores are on the held-out 40 %. This uses my own brute-force `cell_probabilities`, which agrees with `hexcell.cell_probabilities` to within 0.03 per cell (tested at equal spacing); it does not yet call `stop_cell_probabilities`.

### Acquisition (cue cell, mean ± SD, n = 5 seeds × 30 cues)

<iframe src="/cells/acquisition.html" style="width:100%;height:640px;border:0;background:#111418" title="Cell acquisition by well depth"></iframe>

| Wells | Right cell | Time to commit, right cell (s) | Neighbour entries after cue cell | Timed out |
|---|---|---|---|---|
| off | 0.39 ± 0.06 | 3.8 ± 0.2 | 1.5 ± 0.4 | 0.21 ± 0.09 |
| 0.05 | 0.39 ± 0.08 | 5.1 ± 0.4 | 2.7 ± 0.7 | 0.63 ± 0.11 |
| 0.1 | 0.41 ± 0.06 | 5.8 ± 0.2 | 2.9 ± 0.2 | 0.75 ± 0.04 |
| 0.2 | 0.29 ± 0.10 | 6.0 ± 0.0 | 2.5 ± 0.3 | 0.82 ± 0.05 |

- **Finding.** With this user the wells do not help: the right-cell rate is flat up to depth 0.1 and falls at 0.2, time to commit rises with depth, and the sphere crosses more neighbour cells. The hypothesis that wells make a cell easier to hit is **not supported**; the commits that do succeed with deep wells are mostly the 6 s timeout landing in the right cell (time 6.0). Right-cell rates near 0.4 even with wells off say mostly that this user and commit rule are poor at stopping a free sphere in a 0.25 cell, not that the substrate is poor; a better user model (or a larger cell) is needed before depth is judged. Wrong-cell commits fell with depth (0.47 → 0.18) because the sphere stopped less often, not because it stopped more accurately.
- **Spelling** (groups of 5 adjacent cells in a row, 6 groups per seed): the sequence error rate is 1.00 ± 0.00 at every depth, because the per-cell success is 0.28 to 0.39 (cell error 0.61 to 0.72). **Finding:** no 5-cell sequence was spelled correctly; this is a floor effect of the user model and does not discriminate depths.

### Stop-cell prediction at +1 s (spelling sessions, held-out 40 %, n = 5)

<iframe src="/cells/stopcell.html" style="width:100%;height:460px;border:0;background:#111418" title="Stop-cell prediction"></iframe>

| Wells | Predictor | Top-1, all | Top-1, change | Log loss, all | ECE, all |
|---|---|---|---|---|---|
| off | coast | 0.746 ± 0.032 | 0.805 ± 0.040 | 0.631 ± 0.042 | 0.041 ± 0.016 |
| off | tPC, learning | 0.797 ± 0.034 | 0.831 ± 0.040 | 0.515 ± 0.038 | 0.033 ± 0.017 |
| off | tPC, frozen | 0.792 ± 0.029 | 0.831 ± 0.040 | 0.529 ± 0.031 | 0.032 ± 0.013 |
| off | persistence (current cell) | 0.232 ± 0.030 | 0.184 ± 0.049 | 2.43 ± 0.04 | 0.054 ± 0.011 |
| 0.1 | coast | 0.727 ± 0.018 | 0.829 ± 0.058 | 0.690 ± 0.039 | 0.040 ± 0.013 |
| 0.1 | tPC, learning | 0.784 ± 0.017 | 0.880 ± 0.051 | 0.575 ± 0.036 | 0.033 ± 0.012 |
| 0.1 | tPC, frozen | 0.769 ± 0.019 | 0.857 ± 0.046 | 0.595 ± 0.043 | 0.031 ± 0.012 |
| 0.1 | persistence (current cell) | 0.188 ± 0.035 | 0.142 ± 0.032 | 2.40 ± 0.04 | 0.047 ± 0.018 |

Uniform over 37 cells: log loss 3.61, top-1 at chance (1/37 = 0.027). "Change" = a cue appears within the forecast horizon.

- **Finding.** The stop cell at +1 s is the argmax of p(cell) about 73 to 80 % of the time from the wind forecasts, against 19 to 23 % for the current cell. Most of that gain comes from the sphere's own velocity in the coast rollout, which persistence ignores; it is not evidence about the wind forecast.
- **Finding.** tPC beats coast by 4 to 5 points top-1 and 0.06 to 0.12 nats of log loss in both lattices (about 1.5 SD of the seed spread, n = 5, so suggestive and not settled). Frozen tPC is nearly as good as learning (within 0.015 top-1), so most of the gain is the tPC forecast structure and not online learning. In WP7.18 tPC did *not* beat coast on wind error; the two results are consistent only if the endpoint here is dominated by the sphere's momentum and not by the wind, and I have not separated those.
- **Finding.** Calibration is acceptable: ECE 0.03 to 0.04 over all windows (reliability points follow the diagonal in the figure), larger in change windows (0.07 to 0.13, small n) with an under-confident low-confidence bin.
- **Not tested.** The wells are in the forecast rollout as a known force; a forecast that does not know the wells (as the current app path does) was not run. Reversal windows do not exist in these sessions (cue changes are the only change events). The Gaussian here is one isotropic sigma per predictor; `stop_cell_probabilities` propagates a covariance and may differ.
- **No leaks.** The observation file holds only `t, F, P, r, v`; the forecast at frame i is bit-identical when later frames are replaced by noise; the cue is not an input (`tests/test_cell_eval.py`).

Reproduce (about 40 min on 6 cores; versions `cell-eval-0.1`, `wind_tpc-0.1`): `uv run python -m kineticcomputing.interface.cell_eval --out docs/public/cells --seeds 5 --cues 30 --workers 6`, then `uv run python -m kineticcomputing.interface.cell_plots docs/public/cells/eval.json docs/public/cells`; one trace: `uv run python -m kineticcomputing.interface.cell_sim --kind spell --depth 0.1 --seed 0`; tests: `uv run pytest tests/test_cell_eval.py`. Code: `interface/cell_sim.py`, `cell_eval.py`, `cell_plots.py`; results `docs/public/cells/eval.json`.

## Out of scope

Language priors over cell sequences (the next step, see [kinetic typing](/work-packages/wp7-4-adaptive-kinetic-typing)), autonomous sphere action, graph-wave substrates ([#23](https://github.com/EternalGoldenBraid/KineticComputing/issues/23)). No cue input to the predictor.

## Open questions

- Cell count and labels: 37 hexagons for a small alphabet plus controls, or fewer?
- Wells as a potential (sphere snaps to cells), or as a density only used for reading out the guess (no change to the physics)? The first changes the dynamics; the second is purely a readout. Start with the readout and add the wells as a switch.
- Commit rule for a visited cell (dwell, or leave through a neighbour).

**Cue marker (follow-up).** The cue is drawn in a named berry red (`theme.BERRY`, contrast ≥ 4.5:1, distinct from error clay, predicted amber and coast sage) and listed in the scene legend beside the person slots (`cue: <cell>`). It is a marker entity of the view, not a `SlotAssigner` slot: those slots carry tracked body nodes into `X`/`m` and thus Flux, and the cue must never be a predictor input. The horizon label now sits on a ground patch above its tick, so it no longer overlaps cell labels.
