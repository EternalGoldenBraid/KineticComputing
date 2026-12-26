---
parent: research/kinetic-interface
nav: "7.22 Plane-transform gestures"
status: proposed
owner: Helm (coordination); Cairn (model), Moss (app)
issue: 28
date: 2026-12-26
---

# WP7.22: Plane-transform gestures (swipe the paper)

Issue [#28](https://github.com/EternalGoldenBraid/KineticComputing/issues/28). Proposal from Nicklas, 2026-12-26. Nothing here is implemented.

**Image.** Swiping a piece of paper on a table should move it gently, swiftly and easily. The web page is that table. The camera sees the hand moving in a plane, so the action space is the transformations of that plane, and the system gives cues in that space.

## Proposal

```text
action space   similarity group S = {pan (tx, ty), rotation θ, scale s}      4 degrees of freedom
               later: affine (6), homography (8, adds tilt and perspective)
observation    tracked hand points x_i(t), i = 1..n  (n = 1: pan only; n ≥ 2: pan, rotation, scale)
increment      T_t = argmin_T Σ_i w_i |T x_i(t-1) − x_i(t)|²        closed form (Procrustes with scale)
state          q = (tx, ty, log s, θ) with velocity q'
dynamics       M q'' = F(T_t) − Γ q' − K (q − q_rest)               the same second-order law as the sphere; a flick glides
cue            ghost of the paper at q(t + h) from a coast rollout   the planned glide, drawn before it happens
clutch/brake   left fist: T_t ignored; right fist: extra damping    (WP7.21)
saved gesture  named trajectory q(t) in transform space, stored, replayed and matched
```

The sphere of 7.20 is the one-point special case (pan only). Rotation and scale come free with two or more points, which the pointer coarsening of 7.20 already provides.

## Questions

- Which points: the weighted hand points, one hand with the wrist as anchor, or two hands?
- Is the similarity enough, or does the hand's tilt need the affine family?
- What is the rest state and the home position: a spring toward q_rest, or free glide until the clutch?
- Gesture matching: dynamic time warping on q(t), or a learned embedding later (long-term vision).
- The effector: a separate module that turns q into wheel, drag and pinch events for a browser. Under Wayland this needs a virtual input device. Not in scope for the first step.

## Work split

- **Cairn:** `transform.py`: the Procrustes increment (with weights, dropout and the clutch), the second-order state, the coast rollout for the ghost, gesture storage and a first matcher; synthetic tests (known transforms recovered, noise, glide energy).
- **Moss:** a paper view in the app (a textured rectangle transformed by q, the ghost of the glide, trails), gesture record, save and replay commands, HUD state.
- **Vernier:** the synthetic hand that swipes a flick and a slow drag, recovered transform error, and the glide length against the damping.
