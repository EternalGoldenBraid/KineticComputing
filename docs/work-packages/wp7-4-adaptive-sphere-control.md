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

### Gaussian rollout of the state trajectory (proposal)

Refinement from Nicklas, 2026-12-23: do not sample. Propagate the belief over the full state `x = (r, v, a, …)` (order N) as a mean and covariance, and compare the *trajectory* with a target trajectory.

```text
m_{k+1} = f(m_k, u_k; θ)                      mean (user input u_k is the actuator)
P_{k+1} = J_k P_k J_kᵀ + Q                    covariance, J_k = ∂f/∂x at m_k
L(θ)    = Σ_{k=1..h} KL( N(m_k, P_k) ‖ N(x*_k, S_k) )     x*_k: target state at step k
```

- **Horizon h** is the number of steps the current state is propagated under the current dynamics, `h·dt` seconds. It is a short-horizon, model-predictive picture, with the difference that the user is the actuator: the optimiser chooses θ, not `u`.
- For fixed drive the flux and sphere update is linear in the state, so the propagation is a Kalman predict step. It is exact there, with no sampling. The coupling `F(r)` (trilinear sampling at the sphere) and the deadband are nonlinear, so use the linearisation `J_k` (extended Kalman) and treat the result as approximate. This connects the work to the linear-Gaussian core of [WP3](/work-packages/wp3-kalman).
- The state is Nth order, so the target need not be only a point. `x*_k` can be a trajectory: arrive at the cue with zero velocity and acceleration. That puts the settling requirement in the target and replaces the ad hoc velocity term above. The covariance enters the loss: `E‖r−c‖² = ‖m−c‖² + tr P`, so dynamics with large predicted uncertainty are penalised.
- An Nth-order state gives a local Taylor prediction of order N. A longer horizon needs the dynamics; the extra derivatives only make the first few steps sharper.
- **Visual:** a toggle in the app that draws the predicted mean path with a covariance tube (ellipsoids per step), next to the sphere and the cue.

### Reduced state and rollout code (Cairn, 2026-12-23; proposal, implemented in `interface/predict.py`)

**State chosen:** `x = (r, v, F, P)`, 12 numbers: sphere position and velocity, the flux force `F` at the sphere and its rate `P = dF/dt`. Targets are written in the output `z = (r, v, a)` with `a = (F − γv)/m`, so position, velocity and acceleration targets each get their own covariance.

**Why not a local linearisation of a few cells:** the grid couples cells through the Laplacian, and a stencil would add dozens of states whose parameters (`c`, diffusion) are not what the first experiment adjusts. The 12-state map is the Flux second-order step and the Sphere step with the Laplacian and the advection of `F` by the moving sphere dropped. It is exact for the uniform substrate (tested against a plain Flux + Sphere simulation, error < 1e-9) and a local approximation for the spatial one. Walls and the speed cap are not modelled, so keep the horizon inside the cube. `J` is by finite differences, so a richer `f` can be swapped in unchanged.

**Held and coast both exist** (`mode='held'|'coast'`, open question 11); the loss is the KL sum above against a target that is, by default, the cue at rest with covariance tightening towards the last step (open question 12 stays open: this is one choice). The `E|r−c|²` form is `expected_sq_distance`. Tests (`tests/test_predict.py`): closed-form linear propagation, 2000-sample Monte Carlo (mean and covariance), coast stop point, and the sign of `∂L/∂γ` in an overshooting scenario. No human data is involved.

### Credit assignment and predictive coding (Cairn, 2026-12-23; proposal, implemented in `interface/predict_diff.py`)

Decisions from Nicklas, relayed by Helm: the **coast** stopping point at the cue is the primary loss term (it does not depend on the horizon once the flux force has died away; the stop point is `r_h + (m/γ) v_h`); the held-input trajectory term is secondary (`w_held`, default 0.2). Predictive coding networks ([WP4](/work-packages/wp4-predictive-coding)) are the intended credit-assignment method, so backprop-through-time is not hard-wired.

**Library pick (proposal): PyTorch**, as the optional group `diff` (CPU wheel only; `uv sync --group diff`). Reasons: the project plan names it and predictive-coding code is usually written in it. JAX would also work; nothing here depends on the pick. The numpy `predict.py` stays the reference: tests compare torch against it.

**Energy over an explicit latent trajectory** (weak-constraint, multiple shooting), with `x_0` observed:

```text
e_k = x_k − f(x_{k−1}; θ, u_k)                      local prediction errors, first-class values
E(θ, x_1:h) = Σ_k ½ e_kᵀ e_k / q²  +  target(θ, x_1:h)
```

Two routes to a gradient on θ from the same `E`:

1. **BPTT** (`grad_bptt`): set the latents to the forward rollout (all `e_k = 0`) and differentiate the target through time.
2. **Joint predictive coding** (`joint_step`): each iteration does `x ← x − η_x q² ∂E/∂x` and `θ ← θ − η_θ ∂E/∂θ` together. θ's gradient uses local errors only (each `e_k` touches θ through its own `f(x_{k−1})`). In the online setting the iterations run across frames, warm-started by `shift_latents`. A relax-first variant (`infer_latents` + `grad_local`) exists as a test reference. `adapt_step(theta, window, lr, lam, theta0, mode)` wraps both with a rate limit (2 % per call, in log-parameters) and a trust region (within ±50 % of the baseline `θ0`); it is not wired into the app.

Findings on the 12-state model (synthetic scenario, `h = 30`, `dt = 1/30`; one scenario, no human data; `q = 0.05` unless stated):

- **Fixed point (finding):** at the relaxed fixed point `∂E/∂θ` has the same direction as the BPTT gradient (cosine > 0.999 for `q` = 0.2, 0.05, 0.01) but is smaller; its size tends to BPTT's as `q → 0` (ratio about 0.001, 0.02, 0.3 for those `q`). Condition: inference converged, and `q²·κ/s² ≪ 1`, where `κ` is the sum of squared Jacobian gains from each latent to the final state and `s` the target sd. Otherwise the weak constraint shrinks the gradient.
- **Joint step reaches BPTT's optimum (finding, one fixed scenario, γ only):** BPTT's optimum is γ = 2.725. Joint updating with `η_θ/η_x` = 0.01 / 0.1 reaches 2.57 / 2.60 in 3000 iterations and 2.7 after 6000 (about 1 % bias from the weak constraint). With `η_x = 0.3`.
- **Where it degrades:** at ratio ≥ 1 the latents lag θ, γ oscillates (peak-to-peak about 1.3–1.8) and runs into the trust bound; ratios of 10 to 1000 behave the same. Ratios below about 0.1 are stable but slow (ratio 1e-5 had moved only to 1.53 after 6000 iterations). The ratio is in log-parameter units, so its scale is specific to this parameterisation. Timescale separation is therefore needed, with `η_θ/η_x` of about 0.01–0.1 here.
- **Timing:** one BPTT gradient at `h = 30` takes 3.1 ms; one joint step 0.29 ms (median, CPU, torch 2.16). Both under the 5 ms target.

Reproduce: `uv run pytest tests/test_predict_diff.py` (the scenario is `WIN` in that file).

### Caveats

- **The user adapts too.** A person who has learned the old θ compensates for it. Replaying their motion under a new θ is off-policy, so updates must be small and slow (`λ`, a rate limit), with freeze and reset. Without counterbalanced blocks and a fixed-θ control, an improvement cannot be attributed to the decoder rather than to the participant.
- **The trivial optimum.** Position error alone rewards a higher gain or lower damping. The velocity term and the regulariser are what stop the loss from rewarding twitchy, unstable dynamics. The weights `s`, `μ`, `λ` are open.
- **Start from 7.17.** Calibration fixes the still state first, so adaptation does not learn the noise floor.
- **What θ is.** Start with a few substrate parameters (ρ, γ_s, k_s) and per-node weights (the soft version of the [7.16](/work-packages/wp7-16-subgraph-selection) selection). Keep it small enough to inspect.
- **Privacy.** Logs hold node positions, field summaries and cue only, never frames.

### First deliverable

A cue and trial logger in the app: show a target sphere, record per trial `t, c, r, v, node positions (masked), θ, outcome`, and replay it offline. The loss above can be computed and plotted from a recording before any adaptation is live. This does not exist yet.

**Implemented in the app (2026-12-23, synthetic only):** `uv run kinetic --preset avatar --trials N` (or `T` / `:trial start N`) shows a translucent amber cue, runs rest, cue, acquired, timeout or lost, and streams one JSON line per frame to `data/trials/<date>-<name>.jsonl` in the shared schema (`interface/trials.py`; node positions only, no images). `--replay-trials FILE` plays a log back; `trials.load(path)` yields trials. The cue exerts no force and does not reach Flux. Panel rows `trials`, `cue_radius`, `hold_time`, `rollout`; `:theta save|load NAME` keeps versioned parameter sets in `data/theta/`; `:rollout held|coast|off` (key `O`, since `P` is pause) draws the `predict.rollout` mean path with a 2-sigma tube and shows the predicted KL loss in the trial line. Headless, a scripted synthetic user swipes toward the cue (fast out, slow back; it needs the uniform substrate, which the app selects): about 12 of 15 cues reached in 120 s. **Online adaptation wired (2026-12-23, synthetic only):** `--adapt off|pc|bptt` (default off; needs `uv sync --all-groups` for torch) and `:adapt on|off|freeze|reset|baseline`, panel row `adapt` (`interface/adapt.py`, on `predict_diff.adapt_step`). It adapts kappa, rho, gamma_s, k_s (never the sphere's mass or damping) only while a cue is on, tracking is valid, the sphere moves toward the cue (not during rest, lost, calibration or pause), one step per four frames from the live state (held drive, coast loss primary). Theta0 is the parameter set at the first adaptation or `:adapt baseline`; `:adapt reset` restores it. It freezes itself with a message when a parameter reaches the +-50 % trust bound or the prediction is non-finite. The HUD shows ADAPTING / FROZEN, loss at the first window vs now and the drift from theta0; the trial log keeps theta per frame and `meta.adapt`. Synthetic result (`--headless --preset avatar --trials 20 --adapt pc --seconds 300`): the predicted loss fell from 64 to 2.2 within the first approach (about 4 s), then rho hit the trust bound and it froze, so later trials ran on the adapted values (20 of 20 reached vs 17 of 20 without adaptation, one seed, not a significant difference). So the trust region, not the learning rate, is the binding limit in this demo; loss over many trials is not shown. Not verified: a human reaching with a camera, the feel of the cue size and hold time, and the rollout against real motion (the tube uses an assumed initial spread).

## Separation and evaluation

The cue is used by the training/evaluation loop, not as an input to the deployed motion decoder or a direct attraction force. The user must still control the sphere; otherwise success would not demonstrate learned interpretation. Keep the physics fixed in the initial comparison and change only the personal mapping (e.g. node weights or a small residual transform). The exact algorithm, teaching target, window and regularisation are open.

Compare fixed control, frozen personalised control, and online adaptation on matched/randomised targets, with held-out trials and sessions. Log model versions, update magnitude, directional error, acquisition time/success, overshoot, unintended movement, latency and measured motion path/amplitude as effort proxies. Report uncertainty and distinguish improvement of the participant from improvement of the decoder where the protocol permits.

Synthetic or replay data can validate logging, stability, reset behaviour, and learning mechanics, but cannot demonstrate genuine human co-adaptation. Live trials with Nicklas are required for that claim.

## Next

Once the cue loop, data capture and adaptation baseline are usable, proceed to [adaptive kinetic typing](/work-packages/wp7-4-adaptive-kinetic-typing).
