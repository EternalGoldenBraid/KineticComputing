---
parent: research/index
nav: "Long-term vision"
status: proposal
date: 2026-12-21
---

# Long-term vision: personalized kinematic language

**Status: proposal, long-horizon.** Not a work package. It is kept apart from the initial Bayesian inference experiments (WP2–WP4) and from [WP5](/research/multimodal-kinematic-inference); nothing in them depends on it.

## Idea

A person and the system acquire a shared, personal language of movement. The meaning of a movement is not fixed in advance; it is learned for that person.

## Four strands

1. **Directional cues.** The computer provides a directional cue. The cue is weak supervision: it says roughly where to go, not how.
2. **Freely chosen bodily expressions.** The human freely invents the movement trajectory in response. The system must accept novel, idiosyncratic movements and not a closed vocabulary.
3. **Cross-modal representation learning.** A shared latent space across IMU, camera and other modalities, so a gesture has one representation whichever sensor sees it. WP5's common representation is the first concrete step.
4. **Continual adaptation.** The mapping from movement to control changes as the person's movement, the body and the sensor placement change, without forgetting what was learned.

## Relation to the inference framework

The kinematic state model and factor graph supply interpretable low-level state. The language layer sits above it as a learned mapping from state trajectories to control meaning. Whether it is a latent variable inside the graph or a separate learner is an open question.

## Open questions

- What is the minimal interaction that yields a usable directional cue?
- How is a gesture's meaning confirmed by the user without a fixed vocabulary?
- What counts as drift to follow and what as error to correct?
- Which assumptions of the Bayesian experiments survive once the observation model is learned?

## Not yet decided

Any algorithm, data collection protocol or evaluation. This page records the direction, not a plan.
