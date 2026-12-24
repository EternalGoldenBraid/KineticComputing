---
parent: work-packages/wp7-4-adaptive-sphere-control
nav: "Simulated user sweep"
status: parked
issue: 8
date: 2026-12-23
---

# Adaptive sphere control: synthetic-user evaluation

**Parked: see branch `archive/wp7-4-cue-adaptation`.** The cue-conditioned substrate adaptation was judged premature; the work continues as [WP7.18](/work-packages/wp7-18-predictive-wind-dialogue). The app keeps the cue, trial loop, logger and replay, and the substrate parameters stay fixed.

**Synthetic data only.** Part of [adaptive sphere control](/work-packages/wp7-4-adaptive-sphere-control), issue [#8](https://github.com/EternalGoldenBraid/KineticComputing/issues/8). It tests the offline harness and the sanity of the loss before any human trial. Nothing here says anything about a person adapting.

**Question.** Does a lower prediction-error loss L(θ) mean the same user steers the sphere onto the cue more easily? If not, adapting θ on L is not worth building yet.

## Method

- **User** (`interface/trial_sim.py`): a cluster of five nodes (a hand and four offsets) moved by a noisy controller. It sees the sphere 0.15 s late with 0.02 position noise, pursues the cue with a proportional-derivative command on the perceived state, limits acceleration (6 cube half-sides/s²), adds motor noise, and re-places the hand at the sphere (nodes masked for 0.2 s) when it drifts more than 0.5 away. The policy is fixed and **does not adapt** to θ. θ has no cue term: the cue shapes only the user's command.
- **Plant:** the real `controlmode.Flux` (second order, spatial substrate) and `physics.Sphere`, stepped at 120 Hz, nodes observed at 30 Hz. Cue: random in the cube, 0.5 to 1.2 from the start. A trial ends when the sphere has stayed within 0.15 of the cue for 0.3 s, or after 8 s.
- **Log:** the shared trial schema (JSONL, one line per 30 Hz frame, nodes and sphere only).
- **Metrics** (`interface/trial_eval.py`): success, time to cue (a timeout counts as the time it ran), overshoot along the approach direction, settling time, path length, Fitts-style throughput log₂(D/W+1)/time with W = 2·tol.
- **Loss, one function** `trial_eval.loss(frames, kind)`:
  - `logged`: the simple form, mean over 6 s of |r(t+h) − c|²/2s² + μ|v(t+h)|²/2 from the logged trajectory (h = 1 s, s = 0.3, μ = 1; early-ended trials are padded with their last state).
  - `coast`, `held`: [predict.py](/work-packages/wp7-4-adaptive-sphere-control) `predicted_loss` (Gaussian rollout, KL to an arrive-at-rest target, h = 30 frames, process noise 1e-4) from the state at approach windows (cue on, tracking valid, moving toward the cue). The state (F, dF/dt) is recovered by replaying the logged nodes through `Flux`.
- **Sweep** (`interface/trial_sweep.py`): ρ ∈ {0.1, 0.25, 0.5, 1, 2} × γ_s ∈ {0.25, 0.5, 1, 2, 4}, 30 trials per cell, identical cues and noise seeds in every cell. n = 30 per cell, so a success rate has an SD of about 0.05 to 0.09.

```bash
uv run python -m kineticcomputing.interface.trial_sweep --trials 30 --out docs/public/trials
uv run python -m kineticcomputing.interface.trial_sim --out data/trials/sim.jsonl --trials 20   # one log
uv run python -m kineticcomputing.interface.trial_eval data/trials/sim.jsonl                   # its metrics
```

## Results (synthetic, hypothesis for any real user)

![Metrics over theta](/trials/sweep-metrics.png)

- The substrate changes what the same user achieves. Time to cue is 2.1 s at (ρ 0.1, γ_s 1) and 3.2 s at (ρ 2, γ_s 4); overshoot falls monotonically with γ_s (0.15 to 0.01) while time to cue is U-shaped in γ_s with its minimum near 1. High damping is stable but slow. Success is 0.77 to 1.00 everywhere, so differences in success are mostly within noise.
- κ also matters a lot (κ 3: 4.6 s; κ 20: 0 of 30 acquired, probed separately and not in the sweep).

![Loss vs time to cue](/trials/sweep-loss.png)

Rank correlation of each loss with the on-policy metrics, over the 25 θ cells:

| Loss | time to cue | overshoot | success | settling | throughput |
| --- | --- | --- | --- | --- | --- |
| logged trajectory | +0.62 | +0.10 | −0.37 | +0.11 | −0.26 |
| predicted, coast | −0.00 | +0.52 | −0.36 | −0.36 | +0.13 |
| predicted, held | −0.43 | +0.92 | −0.28 | −0.76 | +0.96 |

**Finding (synthetic, one user model).** The simple logged-trajectory loss is the only one that lines up with how fast the user reaches the cue (rank +0.62, with its minimum in the same low-ρ, γ_s ≈ 0.5 to 1 region). The predicted losses (KL to an arrive-at-rest target) mostly measure overshoot and the cost of the covariance growth: the held-input loss tracks overshoot at +0.92 and *rewards high damping*, which is the slow region, so minimising it alone would drift toward sluggish dynamics. This is the trivial optimum the work package warns about. Their absolute values (about 10³) are dominated by the log-determinant term of the KL and are only meaningful relative to each other.

![Off-policy predicted loss](/trials/sweep-offpolicy.png)

**Fitting θ from one session.** The states of a session recorded at the default θ, re-evaluated under every grid θ (off-policy), put the coast minimum at (ρ 0.1, γ_s 0.25) and the held minimum at (ρ 2, γ_s 4). The on-policy best acquisition is (ρ 0.1, γ_s 1). Neither recovers it: coast picks low damping (overshoot-prone), held picks the highest damping. So with the present targets, a loss minimiser on this user would not find the best θ.

## Closed-loop adaptation (synthetic, hypothesis)

`interface/trial_adapt.py` runs Moss's `Adapter` (`interface/adapt.py`) inside `trial_sim` through a per-frame hook: 30 trials per session, θ carried across trials, 5 seeds, paired against adaptation off. The *frozen* control applies the final adapted θ from trial 1 on, so it separates "adapted θ is bad" from "adapting is disruptive". Values are the mean difference to off ± 95 % CI (t, n = 5).

```
uv run --group diff python -m kineticcomputing.interface.trial_adapt --out docs/public/trials
```

| user | condition | Δ time to cue (s) | Δ overshoot | Δ success |
|---|---|---|---|---|
| default | pc | +2.07 ± 2.51 | +0.18 ± 0.20 | −0.35 ± 0.46 |
| default | bptt | +0.92 ± 0.29 | −0.07 ± 0.01 | −0.11 ± 0.08 |
| default | frozen | +2.31 ± 3.09 | +0.20 ± 0.25 | −0.41 ± 0.53 |
| slow | pc | +3.08 ± 3.48 | +0.26 ± 0.28 | −0.51 ± 0.54 |
| fast | pc | −0.11 ± 0.58 | +0.03 ± 0.05 | +0.01 ± 0.09 |
| noisy | pc | +0.38 ± 0.12 | −0.03 ± 0.01 | −0.01 ± 0.05 |
| delayed | pc | −0.01 ± 0.14 | +0.03 ± 0.04 | −0.01 ± 0.08 |

**Findings (synthetic, one user family).**

- Adaptation does not help here. It is neutral for the fast and delayed users and slower for the default, slow and noisy users; only the default and slow intervals are wide (seed spread large).
- The trust bound saturates in every seed: γ_s reaches −34 to −50 % (three of five at −50 %), κ reaches +50 % in two. The adapter then freezes (state `frozen`). The direction (less damping) is what the held-input loss rewards least and the overshoot term what the coast loss prefers, consistent with the sweep above.
- The frozen control is as bad as pc (default +2.31 s), so the damage comes from the θ that the loss selects, not from the act of adapting.
- bptt shows the least degradation on the default user (lower overshoot, +0.9 s slower).

**Stress** (pc, `finite` = θ stays finite and positive; all held):

| scenario | adapter state | max drift | acquired |
|---|---|---|---|
| tracking lost 1 s | frozen/on | 50 % | 1.0 |
| cue jump at 1 s | frozen | 50 % | 0.2 |
| user stops at 1 s | frozen | 50 % | 0.8 |
| very large noise | on | 0 % | 0.0 |

No crash, no non-finite θ. With very large noise nothing is adapted because no approach is detected, which is safe. Commands: after `freeze` the drift change is 0 %; after `reset` the drift is 0 %.

Not shown: anything about a person; these results must be repeated once Cairn's time/effort loss lands (the current loss has no time cost, as the sweep predicted).

## What this does and does not show

- Confirmed (synthetic): the harness runs end to end; θ changes time to cue and overshoot for a fixed user; the loss definitions are computable from logs.
- Hypothesis: that the logged-trajectory loss is a usable adaptation signal. One simulated user, one family of θ, one cue distribution; the correlation is moderate and the U-shape in γ_s means a loss must include a time cost, not only overshoot and settling.
- Not shown: anything about a person, who would adapt to θ. Live trials with Nicklas are required for that.

## Next

- Add an explicit time or effort term to the predicted target (open question 12: target as a state trajectory), and re-run this sweep as the check.
- Vary the user (delay, noise, kd) to see whether the best θ moves with the user; that is what a personalised θ would need.
- Replace the synthetic logs with the app's real trial logs (`interface/trials.py`, same schema).
