---
parent: work-packages/wp2-lgssm-reference
nav: "LGSSM"
date: 2026-12-21
status: planned
topic: lgssm
owner: local-agent
question: "Do the Kalman filter and RTS smoother coincide with exact Gaussian inference on the LGSSM chain factor graph?"
card:
  gist: "Check Kalman filter and RTS smoother against a dense factor-graph posterior on a synthetic LGSSM."
  tests:
    - {id: filter-dense, name: "Filter equals dense posterior", state: planned, doer: local-agent, rank: 1}
    - {id: smoother-dense, name: "Smoother equals dense posterior", state: planned, doer: local-agent, rank: 2}
---

# LGSSM, factor graph and Kalman filter

2026-12-21. **Planned, not started.** Work package: [WP2](/work-packages/wp2-lgssm-reference).

## Question

Do the Kalman filter and RTS smoother coincide with exact Gaussian inference on the chain factor graph of the same model?

## Setup

- System: constant-velocity 1-D point, $x=(p,v)$, $A=\begin{pmatrix}1&\Delta t\\0&1\end{pmatrix}$, position-only observation $H=(1\;0)$, fixed $Q,R,m_0,P_0$, seeded noise.
- Synthetic data: simulate $T$ steps from the model; keep the true states for scoring.
- Three computations of the posterior:
  1. Kalman filter (recursions).
  2. Dense reference: assemble the joint Gaussian from the factors (information form), condition on $y_{1:T}$, solve. This is the factor graph computed without message passing. For the filter comparison, the reference at $t$ is built from the factors up to $t$ only (no later observations); the smoother comparison uses the full sequence. Chain structure first (review of issue #1).
  3. RTS smoother.
- Later, against the same model: temporal predictive coding.

## Expected

- Filter marginal at $t$ equals the dense posterior of $x_t$ given $y_{1:t}$, and smoother marginals equal dense posteriors given $y_{1:T}$, to numerical precision (≈1e-10).
- Falsifier: any gap above tolerance means a bug in a factor or a recursion.

## Tests (pytest)

- Filter vs. dense for every $t$ (means, covariances).
- Smoother vs. dense (means, covariances).
- Shape and seed reproducibility of the simulator.

## Result

None yet.
