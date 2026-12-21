---
parent: index
nav: Architecture
order: 2
---

# Architecture

**Status: proposal.** Nothing here is implemented yet.

<DocGraph src="/graph/architecture/overview.json" height="560px" />

## Layers

1. **Observation source.** One interface (`timestamp`, `channel`, `value`, `covariance`) with synthetic, recorded and live implementations.
2. **Model.** Variables, factors and their parameters. Starts as a linear Gaussian state-space model (LGSSM); the kinematic graph later contributes its structure and constraints.
3. **Factor graph.** The model's graph form: prior, transition and observation factors over state variables. Independent of any algorithm.
4. **Inference.** Consumes a factor graph, returns beliefs. Candidates: Kalman filter, RTS smoother, temporal predictive coding. None is privileged.
5. **Control mapping.** Beliefs to continuous control signals.
6. **Effectors.** Consume control signals. Kept outside inference.

## First model

$$x_{t+1} = A x_t + w_t,\quad w_t\sim\mathcal N(0,Q)$$
$$y_t = H x_t + v_t,\quad v_t\sim\mathcal N(0,R),\quad x_0\sim\mathcal N(m_0,P_0)$$

Its joint density factorizes as

$$p(x_{0:T},y_{1:T}) = p(x_0)\prod_t p(x_{t+1}\mid x_t)\prod_t p(y_t\mid x_t),$$

which is exactly a chain factor graph. Kalman filtering is sum-product message passing forward along it; the smoother adds the backward pass.

## Where algorithms differ

To be filled by experiments: filtering vs. smoothing (causal vs. full window), exact vs. iterative (predictive coding converges to the same MAP/posterior mean for the linear Gaussian case only under stated conditions), covariance tracking vs. point estimates. See [research questions](/research/).
