---
parent: work-packages/wp7-4-personalised-learning
nav: "Adaptive kinetic typing"
order: 2
status: parked
issue: 8
date: 2026-12-23
---

# Adaptive kinetic typing

**Parked: see branch `archive/wp7-4-cue-adaptation`.** The cue-conditioned substrate adaptation was judged premature; the work continues as [WP7.18](/work-packages/wp7-18-predictive-wind-dialogue). The app keeps the cue, trial loop, logger and replay, and the substrate parameters stay fixed.

**Status: proposed.** Follow-up to [adaptive sphere control](/work-packages/wp7-4-adaptive-sphere-control) under [WP7.4](/work-packages/wp7-4-personalised-learning), issue [#8](https://github.com/EternalGoldenBraid/KineticComputing/issues/8). No implementation or human trial is claimed.

## Research question

Can a continuous, personalised body-to-interface control channel become a discrete symbolic communication channel? A touchscreen keyboard adapts its interpretation of noisy touches and context; here, the observations are movement trajectories, and the decision regions can adapt to each participant.

## Minimal experiment

1. Start with a visible 2D grid of labelled rectangular character cells (a small alphabet first, full alphabet later). Keep the layout fixed initially, even if the decoder's effective decision boundaries move.
2. Present a known word or phrase to the participant. They select its characters with free hand/body movement via the existing control interface (start with a simple pointer/sphere or hand contact and an explicit commit rule).
3. Record time-aligned motion history, pointer/hand location, candidate character probabilities, committed character, cue, and correction events. Use the prompted character as weak supervision when the participant is actually attempting it; do not train on misaligned attempts, aborted selections, or rest as if they were correct.
4. Learn a probabilistic decoder of the intended character from motion evidence. A candidate objective is negative log likelihood / cross entropy of the prompted character under the decoder distribution. Adapt parameters during interaction and across sessions, with freeze/reset and a fixed-grid baseline. Start without a language prior; introduce a contextual language prior later as a separately measured component.
5. Test unseen prompts and free typing with explicit correction/confirmation. The expected phrase must not be an input to the evaluated decoder (otherwise it could type the answer without measuring movement). Context from already committed characters is permissible in later language-prior comparisons.

## Evaluation

Compare a static grid decoder, a personalised frozen decoder, and online adaptation, using held-out prompts and sessions. Measure character error rate (including insertions and deletions), committed characters/min, correction rate, motion path/amplitude, latency, predictive cross entropy and calibration. Retain the no-language-prior baseline to isolate motion interpretation. A lower cross entropy alone is not evidence that communication or physical effort improved.

The information-theoretic analogy is adaptive decoding / changing effective decision regions in observation space; it does not yet imply literal entropy coding, optimal bin sizes, or a particular learned representation. Later work could explore learned layout geometry, movement vocabularies, and mutual information once the first experiment is understood.

## Open questions

- Selection event: dwell, explicit gesture, threshold crossing, or another intentional commit?
- The substrate now has inertia ([WP7.13](/work-packages/wp7-13-body-flux-force) stage 3), so a sphere overshoots a character cell. A commit rule needs hold-to-commit, extra damping near a cell, or direct hand contact. Settle this with the [adaptive sphere control](/work-packages/wp7-4-adaptive-sphere-control) prediction-error work first.
- Metrics: also report standard typing measures (corrected and uncorrected error rate) and Fitts-style throughput in bits/s for the selection step, so results are comparable with the literature.
- Cursor/sphere-mediated selection versus direct hand contact with the grid.
- How to handle repeated characters, corrections, no selection and differing motion capabilities.
- How quickly to adapt without destabilising the user's learned mapping.
- How much prior context improves communication rather than merely predicting the prompted phrase.
