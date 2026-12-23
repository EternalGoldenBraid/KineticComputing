---
parent: index
nav: "Open questions"
order: 7
---

# Open questions

Each question is answered in a decision record or experiment, then removed here.

1. Should the first factor-graph code be a generic graph class or only the chain LGSSM? (Proposal: chain only.)
2. Package layout: one package `kineticcomputing` with submodules `model`, `inference`, `sources`, or separate packages? (Proposal: one package.)
3. Which IMU hardware and sampling rates are expected? Affects the observation interface, not the first experiment.
4. How does the kinematic graph (joints, segments) relate to the factor graph: the same graph, or a structure that generates it? (Aino's lean, issue #1: the physical kinematic graph generates the probabilistic factors. To be discussed before formalizing.)
5. Where does Aino write: GitHub issues, PR comments, or edits to these pages? (Proposal in [conventions](/conventions).)
6. Who can sign the TotalCapture agreement (needs an organisational representative), and does it contain raw IMU data? See [WP5](/research/multimodal-kinematic-inference).
7. Flux ([7.13](/work-packages/wp7-13-body-flux-force)): is a lift made by crouching or stepping intended? The pose origin is the shoulder midpoint, so whole-body translation is removed; that needs an unnormalised or hip-referenced signal. Which frame is meant?
8. Flux: opposite motions (one hand up, one down) cancel in a mean and partly in the spatial substrate. Is cancelling the desired behaviour?
9. Flux: are equal node weights, the node-to-cube scale and the injection constant (`inject` 0.15) adequate on a real camera with a person? Does a sphere away from the moving nodes feel too little force?
10. Face mode ([7.14](/work-packages/wp7-14-face-mode)): what should a face mapping mean: face position in the image to a position in the volume, or face configuration (expression) to field shape?
11. Adaptive sphere control ([7.4](/work-packages/wp7-4-adaptive-sphere-control)): which rollout defines the loss? *Held input* (the user's recorded motion continues, off-policy under a changed θ) or *coasting* (drive set to zero: where does the sphere stop if the user lets go)? Or both, as two terms.
12. Same page: should the target be a state trajectory (position, velocity and acceleration over the horizon, each with its own covariance) instead of the cue position plus a settling term?
