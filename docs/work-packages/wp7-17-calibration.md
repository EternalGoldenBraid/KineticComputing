---
parent: research/kinetic-interface
nav: "7.17 Auto-calibration"
status: active
owner: ux-testbench
issue: 22
date: 2026-12-23
---

# WP7.17: Auto-calibration from stillness

Issue [#22](https://github.com/EternalGoldenBraid/KineticComputing/issues/22). Proposal from Nicklas, 2026-12-23. Stage 1 is implemented (2026-12-23, ux-testbench); see below.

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

## Stage 1 implemented (2026-12-23)

`interface/calibrate.py`; key `K` or `:calibrate` (also the tap `calibrate@T` in an avatar script). A 3 s countdown ("STAY STILL"), then 4 s of node positions kept in memory (numbers only, no frames, nothing written during recording), then the fit is applied and saved to `data/kinetic_settings.json` (`rest_deadband`, `rest_filter_hz`, `filter_opening`). The result line shows sigma_v, the new values and the idle field energy before and after (replaying the same recording through a fresh `Flux`). If the replay is not quieter than the current values, nothing is applied.

- **Noise.** sigma_v per node is the RMS per axis of consecutive-frame velocities; nodes masked by the selection ([7.16](/work-packages/wp7-16-subgraph-selection)) or absent from a slot are ignored, all filled slots are pooled.
- **Closed form.** `rest_filter_hz` from the first-order low-pass variance factor a / (2 - a) so the filtered noise is about 0.01 shoulder widths/s (range 0.5 to 8 Hz); `filter_opening` is capped so the noise acceleration alone raises the cutoff by at most a quarter (otherwise `rest_filter_hz` has no effect on noise); `rest_deadband` = 3 x the filtered noise of the 75th-percentile node, capped at half of `v_full`.
- **Refinement (stage 2, included).** Nelder-Mead over (`rest_filter_hz`, `rest_deadband`) on energy of a smooth (softplus) shrinkage plus a lag penalty (1 / 2 pi `rest_filter_hz`) and a deadband penalty, so the optimum is not "filter everything". Kept only if the replayed idle energy is lower than the closed form.
- **Synthetic check** (`tests/test_calibrate.py`, 12 still nodes, white position noise): recovered sigma_v within 10% of sqrt(2) sigma_x / dt; idle energy 1.6e-5 -> 4.6e-6 at sigma_x = 4 mm-equivalent; more noise gives a lower cutoff and a larger deadband.
- **Limits.** The deadband acts on speed with a steeper ramp (`v_full` is not rescaled), so very noisy input (sigma_v near `v_full`) only improves modestly and the note says "deadband capped". A person who sways or breathes during the window raises the fitted deadband. Not verified with a real camera. The second scenarios (slow wave for lag and gain, rest pose, range of motion) are not built.
- **Demo without a camera:** `uv run kinetic --headless --preset people --jitter 0.004 --avatar-script "calibrate@0.5" --seconds 10`.
