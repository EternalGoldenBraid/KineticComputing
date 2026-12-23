---
parent: work-packages/wp7-4-personalised-learning
nav: "Adaptive sphere control"
order: 1
status: proposed
issue: 8
date: 2026-12-23
---

# Adaptive sphere control

**Status: proposed.** First experiment under [WP7.4](/work-packages/wp7-4-personalised-learning), issue [#8](https://github.com/EternalGoldenBraid/KineticComputing/issues/8). No implementation or human trial is claimed.

## Research question

Can a person and the control system adapt to one another so that the same intended movement becomes easier to express? Today the [flux baseline](/work-packages/wp7-13-body-flux-force) maps observed body motion to the substrate and sphere using fixed parameters. The participant learns this mapping. We want the mapping to learn about the participant as well, both during a session and between sessions.

## Minimal experiment

1. Present a target cue in the existing sphere sandbox. The participant freely chooses a motion to bring the sphere to it; do not prescribe a gesture vocabulary.
2. Record timestamped body observations or inferred state history, validity, cue, sphere position/velocity, applied control and acquisition outcome. Use the existing sensor-independent interface where available; do not require a camera-specific representation.
3. Establish fixed-flux human baseline trials. Use the cue and sphere state to form the prediction error described [below](#prediction-error-formulation-proposal-from-nicklas-2026-12-23). Treat the cue as weak supervision, not ground truth for force at every instant.
4. Fit a small, inspectable personalised control adaptation from motion history, initially in replay or between trials. Preserve the baseline dynamics and compare static-pose, velocity/history and whole-body vs restricted-node inputs if useful.
5. Enable bounded online updates during a live session, then persist/version parameters for the next session. Provide adaptation off/freeze, reset, and restore-baseline controls. Skip or downweight ambiguous trials, tracking loss, rest and unintended motion; preserve a neutral/still state.

## Prediction-error formulation (proposal, from Nicklas, 2026-12-23)

First focus: the sphere and the cue. The aim is a substrate whose dynamics make the sphere *easy for the user to steer onto the cue*. The model must not pull the sphere to the cue itself. The user still moves the body (and so the field); the model only changes how that motion is translated into sphere behaviour.

```text
c           cue position in R³ (known to the training loop only)
r_t, v_t    sphere position and velocity (the observation)
θ           substrate parameters: ρ, γ_s, k_s, c_w, κ, σ, per-node weights w_n
p(r | c) = N(r; c, s² I)                 isotropic Gaussian centred on the cue
```

The cue gives a spatial distribution over where the sphere should be. The prediction error is the negative log-likelihood of the *forward-propagated* sphere state under that distribution. With the isotropic form this is the squared distance:

```text
r̂_{t+h}(θ) = rollout of the flux + sphere dynamics from (F_t, r_t, v_t) for h steps
L(θ) = Σ_t  ‖ r̂_{t+h}(θ) − c ‖² / 2s²  +  μ · ‖ v̂_{t+h}(θ) ‖² / 2  +  λ ‖ θ − θ₀ ‖²
```

- **Why it does not just pull the sphere to the cue.** θ contains no cue term, so no value of θ can inject a force toward `c`. The gradient only changes how the existing body input is converted into motion. Moving the field toward the cue remains the user's job.
- **Overshoot and undershoot.** The forward rollout predicts where the sphere will be. If it passes the cue along the approach direction, the loss rises for dynamics that overshoot (too little damping, too much inertia); if it stops short, the loss rises for dynamics that undershoot. The velocity term `μ‖v̂‖²` rewards settling near the cue.
- **Horizon h.** One frame (33 ms) shows almost no overshoot. `h` should be about the sphere's stopping time (of order 1/γ) so that the consequence of the current motion is visible.
- **Two candidate rollouts**, to be compared and not yet chosen:
  1. *Held input*: continue the recorded body motion for `h` steps. It is the user's own continuation; the training data is off-policy under a changed θ.
  2. *Coasting*: set the drive to zero and ask where the sphere would stop if the user let go now (`r_stop(θ)`). Overshoot is then `r_stop` beyond `c` along the approach direction. It is independent of the user's future actions, so it is cleaner for this question.
- **Gradient.** The flux and sphere update are differentiable (the deadband uses the smooth shrinkage from [7.17](/work-packages/wp7-17-calibration)), so `∇θ L` is computed by backpropagating through the rollout. A derivative-free fit (as in 7.17) is the fallback.
- **Which windows count.** Only deliberate approaches: cue active, tracking valid, sphere moving toward the cue. Skip rest, tracking loss and ambiguous trials. The distance left over comes partly from the user's error, not the dynamics, so the loss should only be read as the part that θ can change.

### Caveats

- **The user adapts too.** A person who has learned the old θ compensates for it. Replaying their motion under a new θ is off-policy, so updates must be small and slow (`λ`, a rate limit), with freeze and reset. Without counterbalanced blocks and a fixed-θ control, an improvement cannot be attributed to the decoder rather than to the participant.
- **The trivial optimum.** Position error alone rewards a higher gain or lower damping. The velocity term and the regulariser are what stop the loss from rewarding twitchy, unstable dynamics. The weights `s`, `μ`, `λ` are open.
- **Start from 7.17.** Calibration fixes the still state first, so adaptation does not learn the noise floor.
- **What θ is.** Start with a few substrate parameters (ρ, γ_s, k_s) and per-node weights (the soft version of the [7.16](/work-packages/wp7-16-subgraph-selection) selection). Keep it small enough to inspect.
- **Privacy.** Logs hold node positions, field summaries and cue only, never frames.

### First deliverable

A cue and trial logger in the app: show a target sphere, record per trial `t, c, r, v, node positions (masked), θ, outcome`, and replay it offline. The loss above can be computed and plotted from a recording before any adaptation is live. This does not exist yet.

## Separation and evaluation

The cue is used by the training/evaluation loop, not as an input to the deployed motion decoder or a direct attraction force. The user must still control the sphere; otherwise success would not demonstrate learned interpretation. Keep the physics fixed in the initial comparison and change only the personal mapping (e.g. node weights or a small residual transform). The exact algorithm, teaching target, window and regularisation are open.

Compare fixed control, frozen personalised control, and online adaptation on matched/randomised targets, with held-out trials and sessions. Log model versions, update magnitude, directional error, acquisition time/success, overshoot, unintended movement, latency and measured motion path/amplitude as effort proxies. Report uncertainty and distinguish improvement of the participant from improvement of the decoder where the protocol permits.

Synthetic or replay data can validate logging, stability, reset behaviour, and learning mechanics, but cannot demonstrate genuine human co-adaptation. Live trials with Nicklas are required for that claim.

## Next

Once the cue loop, data capture and adaptation baseline are usable, proceed to [adaptive kinetic typing](/work-packages/wp7-4-adaptive-kinetic-typing).
