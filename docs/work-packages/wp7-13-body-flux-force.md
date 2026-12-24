---
parent: research/kinetic-interface
nav: "7.13 Whole-body motion-flux force"
status: active
owner: unassigned
issue: 18
date: 2026-12-22
---

# WP7.13: Whole-body motion-flux force

Issue [#18](https://github.com/EternalGoldenBraid/KineticComputing/issues/18). Proposed by Nicklas 2026-12-22; made the baseline of the kinetic interface by Nicklas on 2026-12-23 ([decision 0004](/decisions/0004-flux-baseline)).

**Status: active (baseline). Pruned 2026-12-24:** the app keeps only the spatial substrate with the damped-wave law (no first-order law, no uniform substrate, no `sigma` knob, no 3D volume); parameters have descriptive names (`push_gain`, `inertia`, `damping`, `restoring_pull`, `wave_speed`, `smoothing`, `rest_deadband`, `rest_filter_hz`, `filter_opening`, see [Flux parameters](/work-packages/wp7-13-flux-parameters)). The stage 1 and stage 2 notes below describe the history, in the old names. Stage 1 and stage 2 are implemented (`--control flux`, spatial substrate by default). Hypothesis-level: not verified with a real camera or a person; node weights and scale are unverified. Stage 3 (second-order substrate with inertia) is implemented as the default; feel and defaults are unverified live.

**Problem.** Whole-body movement carries intent (a lift, a sweep) that no single node shows, so the control reads every tracked node.

**Idea.** Infer a 3D intent force from the dynamics of all tracked nodes, with no labels. Raising both hands should create a lift. That lift is stored in a substrate with momentum that decays, and the substrate is the force field the sphere flows in.

## Model

Notation: `x_i(t)` normalised position of node `i` (shoulder-width units, y up), `v_i = dx_i/dt` smoothed by the existing One-Euro filter, `w_i ≥ 0` node weight.

```text
v̄(t)  = Σ w_i v_i / Σ w_i                 (stage 1: w_i = 1 for visible nodes)
p'(t) = -p / τ_s + κ · shape(v̄)           (substrate momentum, decays with τ_s)
F(r,t) = p(t)                               (uniform field in stage 1)
m r'' = F - γ r'                            (existing sphere physics)
```

`shape` is the existing dead zone and saturation applied to `|v̄|`, so a still body gives no force. `κ` and `τ_s` are panel parameters. A fast hands-up gives a lift that fades over about `τ_s` seconds after the motion ends.

## Stages

1. *Uniform mean (implemented).* All visible nodes weigh equally. Uniform force field. Demo: raise and lower both hands, sphere rises and settles.
2. *Spatial (implemented; weights still equal).* Weights from node visibility and node mobility; the substrate becomes a spatial field (nodes act as sources), connecting to [7.11](/work-packages/wp7-11-pose-force-field).
3. *Self-supervised weights (proposal).* Learn which nodes predict useful intent from the dynamics alone, per user. Links to #8 and [7.10](/work-packages/wp7-10-whole-body-conditioning).

## Open questions and risks

- The origin of the normalised pose is the shoulder midpoint, so whole-body translation is removed. A lift made by crouching or stepping needs an unnormalised or hip-referenced signal. Which frame is intended?
- The mean mixes opposite motions (one hand up, one down cancels). Is cancelling the desired behaviour?
- Camera jitter mapped through a mean over many nodes is averaged down; fast arm swings may dominate. Needs a measured check.
- Laptop cameras do not see the hips; the node set is the upper body.
- Face mapping: what should a face input mean in the substrate: where the face is, or its configuration ([7.14](/work-packages/wp7-14-face-mode))?

## Demo (stage 1)

`--control flux` in the sandbox (pose-avatar first, then pose-live): scripted avatar raising both hands, then lowering. Panel parameters `kappa`, `tau_s`. Graph view shows `v̄` as an arrow. Observable: sphere height versus time against the hand height, and lift decay time.

## Stage 2 (implemented, spatial substrate)

`--control flux` now defaults to `substrate spatial` (`:set substrate uniform` restores stage 1). The substrate is a 12³ vector grid over the cube. Each visible node injects momentum at its position (shoulder-width pose scaled like the attract target) along its own One-Euro-filtered velocity, with a Gaussian kernel (`sigma`, default 0.3 of the cube half-side). The grid decays with `tau_s` and diffuses slightly (`diffuse`). The sphere feels the trilinear sample `F(r)`. The cube view shows a dense arrow slice at the sphere's depth (`slice x|y|z`) coloured by |F|, and a heatmap of the energy density ½|F|². Flux is not curl-free, so there is no potential; the heatmap is only a magnitude picture.

Unverified: real camera, how it feels, the node-to-cube scale and the injection constant (`inject` 0.15, a fixed normalisation), equal node weights, and whether a sphere away from the moving nodes feels too little force.

## Stage 3 (implemented, substrate inertia)

First order, `dF/dt = -F/tau_s + kappa*drive`, only tracks the drive, so repeated swipes cannot build up. The default is now a damped wave medium (`--dynamics second`, panel row `dynamics`):

`rho F'' + gamma_s F' + k_s F = c^2 lap F + kappa*drive`

integrated semi-implicitly on a momentum grid P = F' (`P = (rho P + h f)/(rho + gamma h)`, then `F += h P`), with sub-steps chosen from a CFL-type bound on the stiffness `k_s + 12 c^2/dx^2`. Parameters and defaults: `rho` 0.5, `gamma_s` 1, `k_s` 0.6, `c` 0.4 (see [flux parameters](/work-packages/wp7-13-flux-parameters)). `rho = 0` (or `--dynamics first`) is exactly the old law, `tau_s` then applies. The uniform substrate uses the same law for its single momentum.

Energy view in second order: `1/2 rho|P|^2 + 1/2 k_s|F|^2` (kinetic plus restoring; the gradient term is not included), with a K/U split printed in the graph view.

Evidence (`tests/test_substrate.py`, synthetic): rho=0 equals first order; a repeated swipe train grows toward about `kappa*duty/k_s` while first order stays flat; with the drive off the field keeps moving and decays at `gamma_s/rho`; energy bounded at 30 and 60 fps; works with slots. In the swipe clips the 4th swipe peaks at 5.5 against 3.4 for first order.

Unverified: how the defaults feel with a real person (damping ratio about 0.9, near critical), whether accumulation helps or annoys, behaviour with real noisy data (calibration fits were checked only in first order).
