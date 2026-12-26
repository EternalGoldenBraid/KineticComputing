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

## Target for now: a virtual canvas

No web page for now. The paper is a large virtual canvas and the screen is a viewport onto it: q is the viewport's pan, zoom and rotation, so the user climbs the canvas by moving the hand. The canvas holds the hex cells of [7.19](/work-packages/wp7-19-hex-cell-substrate) at several scales (letters, words, phrases), so zooming moves between levels of a token hierarchy. The cue becomes a place on the canvas. This is the same space where a phrase prior can later bias the glide toward likely next cells (compare the zooming text entry of Dasher; a reference to check, not a claim of equivalence). Saved gestures are then paths on the canvas.

The sphere of 7.20 is the one-point special case (pan only). Rotation and scale come free with two or more points, which the pointer coarsening of 7.20 already provides.

## Questions

- Which points: the weighted hand points, one hand with the wrist as anchor, or two hands?
- Is the similarity enough, or does the hand's tilt need the affine family?
- What is the rest state and the home position: a spring toward q_rest, or free glide until the clutch?
- Gesture matching: dynamic time warping on q(t), or a learned embedding later (long-term vision).
- Canvas content: a synthetic tiled canvas with hex cells at 2 to 3 zoom levels, and a cue location. A browser or OS effector (wheel, drag, pinch; Wayland needs a virtual input device) is out of scope.

## Work split

- **Cairn:** `transform.py`: the Procrustes increment (with weights, dropout and the clutch), the second-order state, the coast rollout for the ghost, gesture storage and a first matcher; synthetic tests (known transforms recovered, noise, glide energy).
- **Moss:** a canvas view in the app (a large synthetic canvas, the viewport transformed by q, the ghost of the glide, trails), gesture record, save and replay commands, HUD state.
- **Vernier:** the synthetic hand that swipes a flick and a slow drag, recovered transform error, and the glide length against the damping.

## Model (Cairn, 2026-12-26, synthetic tests only)

`src/kineticcomputing/interface/transform.py`, `tests/test_transform.py`. Proposal status; nothing is wired into the app.

- `increment(x_prev, x_now, w, ok)` returns `Increment(t, log_s, theta, full, n)`: weighted Procrustes with scale, closed form about the weighted centroids. Pan is the centroid displacement of the points valid in both frames (so it depends on which points dropped out; rotation and scale are unaffected). One valid point or an RMS spread below `min_spread` (0.01) falls back to pan only (`full=False`). Noise limits: a small spread amplifies noise into rotation, hence the fallback.
- `PaperState(mass, gamma, kappa, k, gamma_brake, q_rest)`: q = (tx, ty, log s, theta), `M v' = kappa * rate - Gamma v - K (q - q_rest)`, semi-implicit step as the wind substrate. The input is the increment rate, so a flick gives an impulse; the glide after a single-frame flick is kappa v0 dt / (gamma (1 + gamma dt)) (tested to 1e-3), i.e. halves when gamma doubles. K = 0 is the free glide (default), K > 0 returns the paper to `q_rest`. With kappa = gamma the paper follows a steady hand at the hand's speed.
- `step(dt, rate, pointer_gain, brake_gain)`: pointer_gain 0 (the left-fist clutch of `fist.ClutchBrake`) ignores the hand, the paper still glides; brake_gain adds brake_gain * gamma_brake to the damping. `PaperTracker.update(t, x, w, ok, pointer_gain, brake_gain)` chains points, increment and state; a lost hand gives no input and the paper glides.
- `coast(state, h, dt, brake_gain)`: (q (h, 4), v (h, 4)) of the glide with no input, from a copy: the ghost.
- `GestureStore.add/save/load`: named (t, q) trajectories as json, no frames. `match(traj, store, scale, relative, band)`: DTW on the trajectory relative to its start (position invariant), at most 48 points, distance divided by n + m, nearest first. Tested: a slower, eased, offset, noisy swipe ranks the stored right-swipe first at under 0.3 of the next distance; a scaled twist matches the twist.

Open: the rotation/scale pivot (view choice), velocity shaping (a dead zone like the gust's) is not applied, the DTW has no rejection threshold yet (the caller compares distances), no affine family.

