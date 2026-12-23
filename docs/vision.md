---
parent: index
nav: Vision
order: 1
---

# Vision and scope

**Status: proposal.**

## Goal

A general framework that turns body movement into continuous control signals through probabilistic inference over a kinematic graph. The project is equally a research and learning environment.

## Scope now

- Observations from body-worn IMUs; synthetic and recorded data first.
- A working kinetic interface ([WP7](/research/kinetic-interface)): camera pose or hand keypoints drive a sphere through whole-body flux control, as the platform for studying how movement is interpreted (baseline accepted, [decision 0004](/decisions/0004-flux-baseline)).
- Models as factor graphs, inference as swappable algorithms.
- Kalman filtering, smoothing and temporal predictive coding compared inside one Bayesian framework, with the equivalence assumptions stated.

## Later

Cameras and other modalities, differentiable inference (PyTorch), Rust if measured runtime needs justify it.

## Out of scope for now

- A complete motion-tracking system.
- Committing to one inference algorithm.
- Hardware effectors and drivers; the on-screen sphere is the only effector.

## Principles

1. The probabilistic model is decoupled from the inference algorithm.
2. Sensor acquisition, inference and effectors are separate.
3. Synthetic, recorded and live observations share one interface.
4. Mathematical clarity and inspectability come before optimization.
5. Decisions live in the repository, not in chat history.
