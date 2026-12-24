---
parent: work-packages/wp7-13-body-flux-force
nav: "Flux parameters (demos)"
status: active
owner: ux-testbench
issue: 13
date: 2026-12-23
---

# Flux parameters, one at a time

What each panel parameter of the flux force does ([WP7.13](/work-packages/wp7-13-body-flux-force)), shown with short clips.

**Everything here is a synthetic-motion demo, not user data.** Each clip replays one scripted motion through the real flux code (`controlmode.Flux`) and the real sphere physics. Only one parameter changes per clip (low / default / high); the motion, the sphere start (the centre, at rest) and all other parameters are identical. The cube shows the field on the slice through the sphere (arrows and heat: colour = |F|, with the same colour scale in every panel), the grey dots are the skeleton nodes, the blue line the sphere's recent path, and the red line the force on the sphere.

Regenerate with `uv run python -m kineticcomputing.interface.param_clips --out docs/public/clips --page docs/work-packages/wp7-13-flux-parameters.md` (needs `ffmpeg`).

**Limits.** The motions are idealised: clean, noise-free, 30 frames per second, with no tracking dropouts. The numbers are one run each, not a statistic, and depend on the motion. Rank the parameters by what you see, not by the digits. The sphere bounces off the cube walls (restitution 0.5), which clips the largest values. Whether a value feels right to a person is not tested here. `inject` (the per-node injection weight) is not a panel parameter and is not swept.

Numbers per row: peak |F| is the largest force on the sphere; y and x are the sphere's lowest and highest position (cube units, walls at ±0.92); path is the distance the sphere travelled in 5 s.

## push_gain

- Meaning: how hard a gesture pushes: larger = stronger force from the same motion.
- Unit: force per s. Default: 8. Values in the clips: 2.0 / 8.0 / 24.0.
- Reading: Force grows with push_gain but less than in proportion once motion saturates and the sphere meets the cube walls.

### pose motion

Motion: pose (33 nodes): both hands up 1-2 s, down 3-4 s.

<video controls loop muted src="/clips/push_gain-pose.mp4"></video>

| value | peak \|F\| | y min | y max | x min | x max | path |
|---|---|---|---|---|---|---|
| push_gain = 2 | 0.4 | +0.00 | +0.24 | +0.00 | +0.00 | 0.28 |
| push_gain = 8  (default) | 1.4 | +0.00 | +0.92 | +0.00 | +0.00 | 0.97 |
| push_gain = 24 | 2.9 | +0.00 | +0.92 | +0.00 | +0.00 | 1.13 |

### hand motion

Motion: hand (21 nodes): sweep to image-right 1-1.6 s, back 3-3.6 s (mirror on: the sphere goes left first).

<video controls loop muted src="/clips/push_gain-hand.mp4"></video>

| value | peak \|F\| | y min | y max | x min | x max | path |
|---|---|---|---|---|---|---|
| push_gain = 2 | 1.0 | +0.00 | +0.00 | -0.57 | +0.00 | 0.80 |
| push_gain = 8  (default) | 4.1 | +0.00 | +0.00 | -0.92 | +0.00 | 1.72 |
| push_gain = 24 | 8.9 | +0.00 | +0.00 | -0.92 | +0.78 | 3.00 |

### face motion

Motion: face (23 nodes): nod 1-1.8 s, shake 3-4 s.

<video controls loop muted src="/clips/push_gain-face.mp4"></video>

| value | peak \|F\| | y min | y max | x min | x max | path |
|---|---|---|---|---|---|---|
| push_gain = 2 | 0.4 | -0.08 | +0.00 | -0.04 | +0.00 | 0.20 |
| push_gain = 8  (default) | 1.7 | -0.36 | +0.00 | -0.17 | +0.00 | 0.68 |
| push_gain = 24 | 4.9 | -0.92 | +0.00 | -0.32 | +0.00 | 1.70 |

## smoothing

- Meaning: how fast the field smooths out: larger = blurrier field.
- Unit: 1/s. Default: 0.3. Values in the clips: 0.0 / 0.3 / 1.5.
- Reading: In these motions the effect is small: smoothing mostly blurs fine structure of the field.

### pose motion

Motion: pose (33 nodes): both hands up 1-2 s, down 3-4 s.

<video controls loop muted src="/clips/smoothing-pose.mp4"></video>

| value | peak \|F\| | y min | y max | x min | x max | path |
|---|---|---|---|---|---|---|
| smoothing = 0 | 1.5 | +0.00 | +0.92 | +0.00 | +0.00 | 0.98 |
| smoothing = 0.3  (default) | 1.4 | +0.00 | +0.92 | +0.00 | +0.00 | 0.97 |
| smoothing = 1.5 | 1.4 | +0.00 | +0.92 | +0.00 | +0.00 | 0.96 |

## wave_speed

- Meaning: wave speed: how fast a push spreads through the cube as a wave; 0 = no propagation.
- Unit: half-sides/s. Default: 0.4. Values in the clips: 0.0 / 0.4 / 1.5.
- Reading: Wave speed lets the medium carry the disturbance away from the nodes: a fast medium spreads and weakens the push at the sphere; 0 keeps it local.

### pose motion

Motion: pose (33 nodes): both hands up 1-2 s, down 3-4 s.

<video controls loop muted src="/clips/wave_speed-pose.mp4"></video>

| value | peak \|F\| | y min | y max | x min | x max | path |
|---|---|---|---|---|---|---|
| wave_speed = 0 | 1.6 | +0.00 | +0.92 | +0.00 | +0.00 | 0.95 |
| wave_speed = 0.4  (default) | 1.4 | +0.00 | +0.92 | +0.00 | +0.00 | 0.97 |
| wave_speed = 1.5 | 0.4 | +0.00 | +0.38 | +0.00 | +0.00 | 0.40 |

### hand motion

Motion: hand (21 nodes): sweep to image-right 1-1.6 s, back 3-3.6 s (mirror on: the sphere goes left first).

<video controls loop muted src="/clips/wave_speed-hand.mp4"></video>

| value | peak \|F\| | y min | y max | x min | x max | path |
|---|---|---|---|---|---|---|
| wave_speed = 0 | 5.4 | +0.00 | +0.00 | -0.92 | +0.00 | 1.43 |
| wave_speed = 0.4  (default) | 4.1 | +0.00 | +0.00 | -0.92 | +0.00 | 1.72 |
| wave_speed = 1.5 | 0.7 | +0.00 | +0.00 | -0.52 | +0.00 | 0.63 |

## mouth

- Meaning: face only: an open mouth multiplies push_gain by 1 to 3.
- Unit: switch. Default: off. Values in the clips: off / on.
- Reading: An open mouth (jawOpen 0.8 during the nod) raises push_gain to 2.6 times; the clip shows the larger force.

### face motion

Motion: face (23 nodes): nod 1-1.8 s, shake 3-4 s.

<video controls loop muted src="/clips/mouth-face.mp4"></video>

| value | peak \|F\| | y min | y max | x min | x max | path |
|---|---|---|---|---|---|---|
| mouth = off  (default) | 1.7 | -0.36 | +0.00 | -0.17 | +0.00 | 0.68 |
| mouth = on | 4.3 | -0.92 | +0.00 | -0.07 | +0.00 | 1.39 |

## inertia

- Meaning: inertia of the medium: larger = slower to start and to stop, repeated swipes accumulate more.
- Unit: s. Default: 0.5. Values in the clips: 0.1 / 0.5 / 2.0.
- Reading: More inertia delays the response and lets repeated swipes keep adding.

### swipes motion

Motion: hand (21 nodes): four swipes to image-right, 0.25 s out and 0.75 s back, one per second from 0.5 s.

<video controls loop muted src="/clips/inertia-swipes.mp4"></video>

| value | peak \|F\| | y min | y max | x min | x max | path | peak \|F\| in swipes 1 / 2 / 3 / 4 |
|---|---|---|---|---|---|---|---|
| inertia = 0.1 | 4.2 | +0.00 | +0.00 | -0.16 | +0.92 | 1.33 | 4.1 / 4.2 / 0.4 / 0.5 |
| inertia = 0.5  (default) | 3.3 | +0.00 | +0.00 | -0.14 | +0.92 | 1.32 | 2.5 / 3.3 / 0.6 / 0.5 |
| inertia = 2 | 1.4 | +0.00 | +0.00 | -0.07 | +0.92 | 1.14 | 0.4 / 1.4 / 1.3 / 0.4 |

## damping

- Meaning: damping of the medium: momentum dies out in inertia / damping seconds; a steady drive moves the field at push_gain / damping.
- Unit: 1/s. Default: 1. Values in the clips: 0.5 / 1.0 / 3.0.
- Reading: Less damping lets momentum survive between swipes, so the build-up is larger; more damping flattens it.

### swipes motion

Motion: hand (21 nodes): four swipes to image-right, 0.25 s out and 0.75 s back, one per second from 0.5 s.

<video controls loop muted src="/clips/damping-swipes.mp4"></video>

| value | peak \|F\| | y min | y max | x min | x max | path | peak \|F\| in swipes 1 / 2 / 3 / 4 |
|---|---|---|---|---|---|---|---|
| damping = 0.5 | 4.0 | +0.00 | +0.00 | -0.17 | +0.92 | 1.45 | 2.9 / 4.0 / 0.8 / 0.8 |
| damping = 1  (default) | 3.3 | +0.00 | +0.00 | -0.14 | +0.92 | 1.32 | 2.5 / 3.3 / 0.6 / 0.5 |
| damping = 3 | 1.7 | +0.00 | +0.00 | -0.08 | +0.92 | 1.11 | 1.5 / 1.7 / 0.8 / 0.2 |

## restoring_pull

- Meaning: restoring pull toward zero: 0 = free momentum, the field may drift on; larger = it relaxes back sooner and builds up less.
- Unit: 1/s. Default: 0.6. Values in the clips: 0.0 / 0.6 / 3.0.
- Reading: Restoring pulls the field back to zero: with 0 momentum is free and keeps growing; with a high value the field relaxes and little build-up is seen.

### swipes motion

Motion: hand (21 nodes): four swipes to image-right, 0.25 s out and 0.75 s back, one per second from 0.5 s.

<video controls loop muted src="/clips/restoring_pull-swipes.mp4"></video>

| value | peak \|F\| | y min | y max | x min | x max | path | peak \|F\| in swipes 1 / 2 / 3 / 4 |
|---|---|---|---|---|---|---|---|
| restoring_pull = 0 | 3.3 | +0.00 | +0.00 | -0.15 | +0.92 | 1.35 | 2.4 / 3.3 / 0.7 / 1.0 |
| restoring_pull = 0.6  (default) | 3.3 | +0.00 | +0.00 | -0.14 | +0.92 | 1.32 | 2.5 / 3.3 / 0.6 / 0.5 |
| restoring_pull = 3 | 3.0 | +0.00 | +0.00 | -0.11 | +0.92 | 1.19 | 2.7 / 3.0 / 0.3 / 0.1 |
