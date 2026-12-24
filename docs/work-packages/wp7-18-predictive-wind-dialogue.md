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

*To be written by Cairn:* the computational graph of the causal temporal predictive coding model (`interface/wind_tpc.py`), the planar slice chosen, and the simplest choices made.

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

**Stand-in predictor.** `interface/windpred.py` `SourcePredictor` (version `stub-ar1-1`) recovers the source from the observed wind transition, u = (rho dP + gamma_s P + k_s F)/kappa, and forecasts it decaying by a factor a per step, learned by LMS on its own one-step errors. `make_predictor()` is the single swap point for `WindTPC.observe(t, s)` / `.forecast(s, h)`.

**Log** (`--wind-log NAME` → `data/wind/NAME.jsonl`, gitignored, streamed, one line per forecast): `t`, `s` = {`F`, `P`} observed wind at the sphere, `r`, `v`, `pred` = {`h`, `dt`, `r` predicted path, `coast`}, `model` = {`model`, `version`, `a`, `update` learn|frozen|off, `err`}. The subsequent actual trajectory is the later `r` of the same file joined by `t`, so a forecast never holds future data. Not yet aligned with the wind_eval format; field names are the only part to agree on.

**Planar mode (proposal, nothing rewritten).** The smallest compatible view is a read-only slice of the existing 12³ F and P grids at the sphere's z (or z = 0): the (x, y) components, 12×12×2 numbers each, with the sphere projected to (x, y). Limits: the z force is ignored and the z±1 Laplacian coupling is lost if the slice is evolved on its own, so the slice is for observing and predicting, not a separate physics.

**Not verified:** a real keyboard, a camera, and whether the predicted path is intelligible live. The stand-in is not the Cairn model; paths here are short because the scripted sphere is near the cue.

## Acceptance (from the issue)

1. This page, with WP7 navigation and status in sync.
2. Synthetic repeatable traces; tPC compared with coast; the failures reported as results. No human-learning claim from synthetic data.
3. A prediction log with no future leakage; learning on vs frozen.
4. A camera-free demo; then an optional short live session with Nicklas to see whether the display is intelligible. Never record camera frames.
5. Tests: the predictor does not read the cue or pose identity; enabling it cannot change the passive trajectory; no held future observations; reset and freeze work.
