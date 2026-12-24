---
parent: research/kinetic-interface
nav: "7.18 Predictive wind dialogue"
status: active
owner: Helm (coordination); Cairn (model), Vernier (evaluation), Moss (app)
issue: 24
date: 2026-12-24
---

# WP7.18: Predictive wind dialogue

Issue [#24](https://github.com/EternalGoldenBraid/KineticComputing/issues/24). Proposal from Nicklas and Aino, 2026-12-24. Separate from the graph-wave substrate investigation in #23.

**Hypothesis.** Showing the sphere's prediction of its own near-future trajectory gives the human feedback about how their motion is interpreted. The human can change their motion in response; the predictor learns from the subsequent wind observations. A correction is an informative prediction error, with no correction label and no knowledge of the cue.

**Scope.** A minimal observational experiment. The passive sphere, the flat (planar) domain, the motion-to-wind mapping and the substrate dynamics and parameters are frozen. The predictor sees only the wind state `s = (F, P)`: no pose, no tracker identities, no cue and no future frames. The cue stays visible to the human and the evaluator only. The forecast is shown as feedback and never applies force to the live sphere. No autonomous action, no destination inference, no landscape deformation.

The earlier cue-conditioned substrate adaptation is parked on the branch `archive/wp7-4-cue-adaptation` (see [WP7.4](/work-packages/wp7-4-personalised-learning)); it is not part of this work package.

## Model

`src/kineticcomputing/interface/wind_tpc.py` (Cairn), tests in `tests/test_wind_tpc.py`. Proposal, not a decision.

**Planar slice.** The smallest compatible representation is one z-plane of the 12³ grid, in-plane components only: `s = (F, P)` of shape `(2, 12, 12, 2)`. `slice_state(flux)` reads it from a `Flux` (middle layer); `embed(F2)` puts a planar force back on a grid (the same on every z layer, zero z component) so the unchanged sphere can sample it. The transition `Substrate.step` is `Flux._step2` written on the plane (same law and substep rule, Laplacian and diffusion in-plane); a test checks it against `Flux.step` on a z-invariant field to 1e-12. Limitation: the real drive is a 3D Gaussian injection, so its out-of-plane part is not a planar drive; the latent absorbs it.

**Computational graph.** The predictor sees `(t, s)` and nothing else.

```text
z[t+1]^ = A z[t]                              latent, L = 18 = 2 x 3x3 Gaussian-basis coefficients (the wind-driving source)
u[t]    = Phi B z[t]                          source field on the plane (n, n, 2), Phi fixed
s[t+1]^ = f(s[t], u[t]) = f(s[t], 0) + G u[t]   f = the substrate step, affine in u
e_s = s[t+1] - s[t+1]^,   e_z = z[t] - A z[t-1]
E   = |e_s|^2 / 2 sig_s^2 + |e_z|^2 / 2 sig_z^2
```

`observe(t, s)`: the residual `s[t+1] - f(s[t], 0)` is explained by `G Phi B z`; `z[t]` is relaxed to the minimum of `E` (quadratic, so one linear solve), then the weights move more slowly: `A` toward the forgetting-ridge least-squares map `z[t-1] -> z[t]` (the preconditioned form of `-dE/dA`), `B` by the normalised gradient, and `rho(A)` is capped at 0.995. `forecast(s, h)` rolls `z <- A z` and `s <- f(s, Phi B z)` from the given `s` and returns the predicted `F`, `P` and source fields; `coast(s, h)` is the same rollout with `u = 0`. Nothing touches a `Flux` or a sphere.

**API.** `WindTPC(sub=Substrate(), k=3, ...)`; `.observe(t, s) -> {e_s, e_z, E}`; `.forecast(s=None, h=None) -> Forecast(t, F, P, u)`; `.coast(s, h)`; `.freeze()`, `.unfreeze()`, `.reset()`, `.state_dict()`; `slice_state(flux)`, `embed(F2)`, `Substrate.from_flux(flux)`. `h` is in steps of the mean observation interval (default 1 s).

**What I found while building it.** One deterministic planar source that moves and reverses (2 s period), 700 frames at 30 fps, forecast +1 s, n = 74 forecasts after 500 frames of learning. One synthetic trace, with `sig_z` chosen on it: this is not an evaluation.

| Predictor | endpoint error of F at +1 s (mean L2 over the plane) |
| --- | --- |
| coast (u = 0) | 0.648 |
| tPC, learning on | 0.23 |
| tPC, frozen at A = 0.8 I | 0.635 |

- `A` must be learned: frozen, the latent only decays and the forecast is no better than coast.
- Latent inference by a few gradient steps stalled in the poorly conditioned directions of the Gaussian basis (z stayed at its own prediction there, and learning then fitted its own output). Solving the quadratic exactly fixed that.
- The result is sensitive to `sig_z`, the prior on the latent transition: 3e-3 gives 0.64 (no gain), 1e-2 gives 0.23, 3e-2 gives 0.53, 1.0 gives 1.0 (worse than coast). The default 1e-2 was set on this trace. Orthonormalising the basis was worse (0.99).
- One-step prediction of the latent barely constrains a slow rotation (6 degrees per frame here), so a longer horizon is not guaranteed; the damped, non-rotating solution is the failure mode.
- Other sources (two sources, stillness, swipes) are for Vernier's evaluation; I claim nothing beyond this trace.

Reproduce: `uv run pytest tests/test_wind_tpc.py`.

## Synthetic evaluation

*To be written by Vernier:* deterministic traces (swipes, reversals, stillness, two sources), causal tPC against coast at matched horizons on chronological held-out segments, leakage tests, learning on vs frozen, and the limitations found.

## App

The app draws where the sphere is predicted to go. Two paths from the current sphere and wind state, both rolled through the unchanged wind and sphere integrators (picture only, never a force):

- **coast** (dim sage): the wind is not driven further.
- **predicted** (amber, horizon tick and label, 1.0 s): the predictor's expected source over the next second.

![Predicted and coast paths, synthetic avatar](/ui/predict-paths.png)

*Synthetic avatar script, no camera.* The predictor sees only the wind state at the sphere, s = (F, P), and its time stamp; not the pose, the cue or future frames (tested).

**Reproduce (camera-free).**

```
uv run kinetic --headless --preset avatar --trials 3 --predict both --wind-log demo --seconds 10 --shots 4 --size 1440x900 --out data/demo
uv run kinetic --preset avatar --predict both      # live: O cycles off/on/coast/both
```

**Controls.** `:predict on|off|coast|both` (key `O`), `:learn on|off|freeze|reset` (panel rows `predict`, `learn`; HUD shows `learn <state> a=<value>`). Learning is independent of the substrate parameters, which stay fixed.

**Predictor.** Default `--predictor tpc`: Cairn's `WindTPC` (`interface/wind_tpc.py`, `wind_tpc-0.1`), wrapped by `windpred.TPCPredictor` (the one swap point is `make_predictor`). Each frame it observes only `slice_state(flux)` and the time stamp. Its forecast force fields (`Forecast.F`, one per step, about 1 s) are embedded with `embed()` into the grid and sampled at a copy of the live sphere, which is stepped by the unchanged `Sphere.step`; coast uses `WindTPC.coast()` through the same roller. No covariance tube for this model. `--predictor stub` keeps the earlier one-source AR(1) fallback (`stub-ar1-1`, with tube). The HUD shows `learn <state> <kind> ρ(A)=…` (spectral radius of A for tpc).

**Log** (`--wind-log NAME` → `data/wind/NAME.jsonl`, gitignored, streamed, one line per forecast): `t`, `s` = {`F`, `P`} observed wind at the sphere, `r`, `v`, `pred` = {`h`, `dt` (the observation step), `r` predicted path, `coast`}, `model` = the predictor's own status ({`model` wind_tpc, `version`, `update` learn|frozen|off, `n_obs`, `updates`, `spectral_radius`, `err` = |e_s| from `observe`}; the stub reports `a` instead). The subsequent actual trajectory is the later `r` of the same file joined by `t`, so a forecast never holds future data. Not yet aligned with the wind_eval format; field names are the only part to agree on.

**Planar mode (proposal, nothing rewritten).** The smallest compatible view is a read-only slice of the existing 12³ F and P grids at the sphere's z (or z = 0): the (x, y) components, 12×12×2 numbers each, with the sphere projected to (x, y). Limits: the z force is ignored and the z±1 Laplacian coupling is lost if the slice is evolved on its own, so the slice is for observing and predicting, not a separate physics.

**Not verified:** a real keyboard, a camera, and whether the predicted path is intelligible live. The scripted avatar moves slowly, so the paths in the screenshot are short; the uniform substrate's grid is only the slice the model observes. The forecast moves the sphere through the sampled planar field, so the z force is absent.

## Acceptance (from the issue)

1. This page, with WP7 navigation and status in sync.
2. Synthetic repeatable traces; tPC compared with coast; the failures reported as results. No human-learning claim from synthetic data.
3. A prediction log with no future leakage; learning on vs frozen.
4. A camera-free demo; then an optional short live session with Nicklas to see whether the display is intelligible. Never record camera frames.
5. Tests: the predictor does not read the cue or pose identity; enabling it cannot change the passive trajectory; no held future observations; reset and freeze work.
