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
3. Establish fixed-flux human baseline trials. Use the cue and sphere state to derive candidate teaching signals for useful control (for example desired direction during a deliberate approach, braking/settling near the target). Treat the cue as weak supervision, not ground truth for force at every instant.
4. Fit a small, inspectable personalised control adaptation from motion history, initially in replay or between trials. Preserve the baseline dynamics and compare static-pose, velocity/history and whole-body vs restricted-node inputs if useful.
5. Enable bounded online updates during a live session, then persist/version parameters for the next session. Provide adaptation off/freeze, reset, and restore-baseline controls. Skip or downweight ambiguous trials, tracking loss, rest and unintended motion; preserve a neutral/still state.

## Separation and evaluation

The cue is used by the training/evaluation loop, not as an input to the deployed motion decoder or a direct attraction force. The user must still control the sphere; otherwise success would not demonstrate learned interpretation. Keep the physics fixed in the initial comparison and change only the personal mapping (e.g. node weights or a small residual transform). The exact algorithm, teaching target, window and regularisation are open.

Compare fixed control, frozen personalised control, and online adaptation on matched/randomised targets, with held-out trials and sessions. Log model versions, update magnitude, directional error, acquisition time/success, overshoot, unintended movement, latency and measured motion path/amplitude as effort proxies. Report uncertainty and distinguish improvement of the participant from improvement of the decoder where the protocol permits.

Synthetic or replay data can validate logging, stability, reset behaviour, and learning mechanics, but cannot demonstrate genuine human co-adaptation. Live trials with Nicklas are required for that claim.

## Next

Once the cue loop, data capture and adaptation baseline are usable, proceed to [adaptive kinetic typing](/work-packages/wp7-4-adaptive-kinetic-typing).
