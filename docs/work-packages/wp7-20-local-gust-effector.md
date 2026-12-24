---
parent: research/kinetic-interface
nav: "7.20 Local gust effector"
status: proposed
owner: Helm (coordination); Cairn (model), Moss (app), Vernier (evaluation)
issue: 26
date: 2026-12-24
---

# WP7.20: Local gust effector

Issue [#26](https://github.com/EternalGoldenBraid/KineticComputing/issues/26). Proposal from Nicklas, 2026-12-24. Nothing here is implemented.

**Observation.** Steering the sphere to a cell is very hard ([7.19](/work-packages/wp7-19-hex-cell-substrate)). The flux effector is global: every body node drives the whole substrate, and the sphere reads the field at its own position. A slow global wind can only nudge.

**Image.** Wind seen from a window, used to move a squirrel from one branch to another. A local gust requires the user to move with the squirrel, and allows it: where the hand is relative to the sphere decides the push.

## Proposal

```text
gust      G(r) = Σ_n  m_n · K(|r − r_n|) · u_n        r_n, u_n: node position and velocity in the plane
kernel    K(d) = exp(−d² / 2ℓ²)                        reach ℓ is the parameter (ℓ → ∞ recovers the global wind)
sphere    m r'' = G(r) − ∇U(r) − γ r'
```

Nodes come from the existing `Selection` (a fingertip or wrist is the natural pointer). Body and sphere must share the plane coordinates, so the user can see where to move.

## Questions

- Which reach ℓ makes steering feasible, with a hand near the sphere and not across the screen?
- Does the local gust replace the flux field or sit beside it (the wave substrate as the carrier of the gust)?
- Does the predictor ([7.18](/work-packages/wp7-18-predictive-wind-dialogue)) still see a meaningful wind state?

## Work split

- **Cairn:** the gust model with reach ℓ, built on the planar substrate, with ℓ → ∞ matching the current wind; tests.
- **Moss:** a pointer mode in the app (`:reach ℓ`, show the reach as a soft disc around the pointer node and the sphere), same logs plus ℓ.
- **Vernier:** the synthetic user steers with a hand that must approach the sphere; compare acquisition at several ℓ against the current global wind.
