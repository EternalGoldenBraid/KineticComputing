---
parent: research/kinetic-interface
nav: "7.17 Auto-calibration"
status: proposed
owner: ux-testbench
issue: 22
date: 2026-12-23
---

# WP7.17: Auto-calibration from stillness

Issue [#22](https://github.com/EternalGoldenBraid/KineticComputing/issues/22). Proposal from Nicklas, 2026-12-23. Nothing here is implemented.

**Problem.** With hand-tuned parameters the idle field is noisy: detector jitter on a still body is read as motion and injected into the flux.

**Idea.** A calibration step runs scenarios. The first is *stay still* for a few seconds. Under the assumption that the person is still, any node velocity is noise, so the idle field should be zero. Fit the parameters that make it so.

## Model (proposal)

```text
v̂_i = filter(x_i; θ)                      θ = (min_cutoff, beta, deadband δ)
drive_i = shape(v̂_i), shape zero for |v̂| < δ
loss(θ) = mean ‖F(t)‖²  over the still window  +  λ · lag(θ)
```

- The still window gives each node's noise statistics directly: velocity noise σ_v per node. A closed-form first step is `δ = k·σ_v` (for example `k = 3`) and a cutoff chosen from the noise spectrum. This needs no gradient.
- Gradient descent on θ is the general version. The pipeline is cheap and differentiable except for the deadband threshold (use a smooth shrinkage). Without the `lag` term the optimum is always "filter everything", so a second scenario that measures responsiveness is needed.
- Scenarios, in order: still (noise floor), then later a slow wave (lag and gain), a rest pose (anchor), and a range-of-motion sweep (scale).

## Assumptions and risks

- People are never perfectly still: breathing and sway are real motion at low amplitude. A deadband above that sway makes the interface insensitive to slow small movements.
- Per-node noise depends on visibility and distance, so calibration is per session and per selection ([7.16](/work-packages/wp7-16-subgraph-selection)).
- Do not store camera frames; only the fitted parameters and noise summaries.

## Work needed

1. A `calibrate` command and a panel action: countdown, record N seconds of node positions in memory, report σ_v per node.
2. Closed-form fit of the deadband and filter cutoff, then optional gradient refinement.
3. Apply the fitted values and save them to the settings file. Show before and after idle field energy.
4. Test on synthetic still data with known noise: the recovered σ_v matches, and the idle field energy drops.

**Observable.** Idle field energy before and after calibration; the sphere stays at rest while the user is still.
