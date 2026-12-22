---
parent: index
nav: Research
order: 4
---

# Research questions and hypotheses

Status vocabulary: **open**, **supported**, **refuted**, each linking to the experiment that decided it.

| ID | Question or hypothesis | Status | Experiment |
| --- | --- | --- | --- |
| RQ1 | Does the Kalman filter equal forward sum-product on the LGSSM chain factor graph? | open | [LGSSM](/experiments/2026-12-21-lgssm-kalman) |
| RQ2 | Does the RTS smoother equal the full-window MAP/posterior mean from the same graph? | open | [LGSSM](/experiments/2026-12-21-lgssm-kalman) |
| RQ3 | Under which conditions does temporal predictive coding reach the same estimate as the smoother? | open | later |
| RQ4 | Can one representation hold kinematic state, IMU and camera observations, spatial constraints and dynamics for one recorded sequence? | open | [WP5](/research/multimodal-kinematic-inference) |
| H1 | For fixed known (A, Q, H, R), iterative PC with enough iterations matches the smoother's means but not its covariances. | open | later |

Long-horizon direction, not a research question yet: [personalized kinematic language](/research/long-term-vision).
Exploratory, separate from the milestones: [speech eurythmy](/research/eurythmy-exploration).

Current primary direction (proposal): [WP7 Kinetic interface](/research/kinetic-interface), pose state interpreted as intentional control.
