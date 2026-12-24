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

*To be written by Moss:* the camera-free demo with the coast and predicted paths, the predictor controls (`:learn on|off|freeze|reset`, `:predict`), the logging, a screenshot and the exact reproduction commands.

## Acceptance (from the issue)

1. This page, with WP7 navigation and status in sync.
2. Synthetic repeatable traces; tPC compared with coast; the failures reported as results. No human-learning claim from synthetic data.
3. A prediction log with no future leakage; learning on vs frozen.
4. A camera-free demo; then an optional short live session with Nicklas to see whether the display is intelligible. Never record camera frames.
5. Tests: the predictor does not read the cue or pose identity; enabling it cannot change the passive trajectory; no held future observations; reset and freeze work.
