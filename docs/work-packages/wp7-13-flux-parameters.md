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

## kappa

- Meaning: how hard a gesture pushes: larger = stronger force from the same motion.
- Unit: force per s. Default: 8. Values in the clips: 2.0 / 8.0 / 24.0.
- Reading: Force grows with kappa but less than in proportion once motion saturates and the sphere meets the cube walls.

### pose motion

Motion: pose (33 nodes): both hands up 1-2 s, down 3-4 s.

<video controls loop muted src="/clips/kappa-pose.mp4"></video>

| value | peak \|F\| | y min | y max | x min | x max | path |
|---|---|---|---|---|---|---|
| kappa = 2 | 0.4 | +0.00 | +0.24 | +0.00 | +0.00 | 0.28 |
| kappa = 8  (default) | 1.4 | +0.00 | +0.92 | +0.00 | +0.00 | 0.97 |
| kappa = 24 | 2.9 | +0.00 | +0.92 | +0.00 | +0.00 | 1.13 |

### hand motion

Motion: hand (21 nodes): sweep to image-right 1-1.6 s, back 3-3.6 s (mirror on: the sphere goes left first).

<video controls loop muted src="/clips/kappa-hand.mp4"></video>

| value | peak \|F\| | y min | y max | x min | x max | path |
|---|---|---|---|---|---|---|
| kappa = 2 | 1.0 | +0.00 | +0.00 | -0.57 | +0.00 | 0.80 |
| kappa = 8  (default) | 4.1 | +0.00 | +0.00 | -0.92 | +0.00 | 1.72 |
| kappa = 24 | 8.9 | +0.00 | +0.00 | -0.92 | +0.78 | 3.00 |

### face motion

Motion: face (23 nodes): nod 1-1.8 s, shake 3-4 s.

<video controls loop muted src="/clips/kappa-face.mp4"></video>

| value | peak \|F\| | y min | y max | x min | x max | path |
|---|---|---|---|---|---|---|
| kappa = 2 | 0.4 | -0.08 | +0.00 | -0.04 | +0.00 | 0.20 |
| kappa = 8  (default) | 1.7 | -0.36 | +0.00 | -0.17 | +0.00 | 0.68 |
| kappa = 24 | 4.9 | -0.92 | +0.00 | -0.32 | +0.00 | 1.70 |

## tau_s

- Meaning: first-order law only: how long the field remembers a gesture; larger = longer glide.
- Unit: s. Default: 0.6. Values in the clips: 0.2 / 0.6 / 2.0.
- Reading: First-order law only (dynamics set to first for this clip). Longer memory gives a larger and longer push from the same gesture; the opposite motion later has to undo a larger stored momentum.

### pose motion

Motion: pose (33 nodes): both hands up 1-2 s, down 3-4 s.

<video controls loop muted src="/clips/tau_s-pose.mp4"></video>

| value | peak \|F\| | y min | y max | x min | x max | path |
|---|---|---|---|---|---|---|
| tau_s = 0.2 | 1.1 | +0.00 | +0.39 | +0.00 | +0.00 | 0.41 |
| tau_s = 0.6  (default) | 1.8 | +0.00 | +0.80 | +0.00 | +0.00 | 0.80 |
| tau_s = 2 | 2.2 | +0.00 | +0.92 | +0.00 | +0.00 | 0.99 |

### hand motion

Motion: hand (21 nodes): sweep to image-right 1-1.6 s, back 3-3.6 s (mirror on: the sphere goes left first).

<video controls loop muted src="/clips/tau_s-hand.mp4"></video>

| value | peak \|F\| | y min | y max | x min | x max | path |
|---|---|---|---|---|---|---|
| tau_s = 0.2 | 3.3 | +0.00 | +0.00 | -0.92 | +0.00 | 1.49 |
| tau_s = 0.6  (default) | 5.8 | +0.00 | +0.00 | -0.92 | +0.66 | 2.58 |
| tau_s = 2 | 7.1 | +0.00 | +0.00 | -0.92 | +0.00 | 1.78 |

### face motion

Motion: face (23 nodes): nod 1-1.8 s, shake 3-4 s.

<video controls loop muted src="/clips/tau_s-face.mp4"></video>

| value | peak \|F\| | y min | y max | x min | x max | path |
|---|---|---|---|---|---|---|
| tau_s = 0.2 | 2.2 | -0.23 | +0.00 | -0.16 | +0.00 | 0.58 |
| tau_s = 0.6  (default) | 3.2 | -0.54 | +0.00 | -0.15 | +0.00 | 0.73 |
| tau_s = 2 | 3.9 | -0.92 | +0.00 | -0.03 | +0.00 | 1.01 |

## sigma

- Meaning: how far a node's push spreads: larger = broader, softer field.
- Unit: cube half-sides. Default: 0.3. Values in the clips: 0.1 / 0.3 / 0.8.
- Reading: sigma changes the force scale as well as the spread: a wider kernel makes more nodes overlap and add, so peak force rises (hand: about 1 to 8).

### pose motion

Motion: pose (33 nodes): both hands up 1-2 s, down 3-4 s.

<video controls loop muted src="/clips/sigma-pose.mp4"></video>

| value | peak \|F\| | y min | y max | x min | x max | path |
|---|---|---|---|---|---|---|
| sigma = 0.1 | 0.2 | +0.00 | +0.07 | +0.00 | +0.00 | 0.09 |
| sigma = 0.3  (default) | 1.4 | +0.00 | +0.92 | +0.00 | +0.00 | 0.97 |
| sigma = 0.8 | 3.4 | +0.00 | +0.92 | +0.00 | +0.00 | 1.46 |

### hand motion

Motion: hand (21 nodes): sweep to image-right 1-1.6 s, back 3-3.6 s (mirror on: the sphere goes left first).

<video controls loop muted src="/clips/sigma-hand.mp4"></video>

| value | peak \|F\| | y min | y max | x min | x max | path |
|---|---|---|---|---|---|---|
| sigma = 0.1 | 0.5 | +0.00 | +0.00 | -0.17 | +0.01 | 0.35 |
| sigma = 0.3  (default) | 4.1 | +0.00 | +0.00 | -0.92 | +0.00 | 1.72 |
| sigma = 0.8 | 7.4 | +0.00 | +0.00 | -0.92 | +0.92 | 3.20 |

### face motion

Motion: face (23 nodes): nod 1-1.8 s, shake 3-4 s.

<video controls loop muted src="/clips/sigma-face.mp4"></video>

| value | peak \|F\| | y min | y max | x min | x max | path |
|---|---|---|---|---|---|---|
| sigma = 0.1 | 0.2 | -0.04 | +0.00 | -0.02 | +0.00 | 0.09 |
| sigma = 0.3  (default) | 1.7 | -0.36 | +0.00 | -0.17 | +0.00 | 0.68 |
| sigma = 0.8 | 2.9 | -0.92 | +0.00 | -0.32 | +0.00 | 1.52 |

## diffuse

- Meaning: how fast the field smooths out: larger = blurrier field.
- Unit: 1/s. Default: 0.3. Values in the clips: 0.0 / 0.3 / 1.5.
- Reading: In these motions the effect is small (peak force and path agree within a few percent): diffusion mostly blurs fine structure of the field.

### pose motion

Motion: pose (33 nodes): both hands up 1-2 s, down 3-4 s.

<video controls loop muted src="/clips/diffuse-pose.mp4"></video>

| value | peak \|F\| | y min | y max | x min | x max | path |
|---|---|---|---|---|---|---|
| diffuse = 0 | 1.5 | +0.00 | +0.92 | +0.00 | +0.00 | 0.98 |
| diffuse = 0.3  (default) | 1.4 | +0.00 | +0.92 | +0.00 | +0.00 | 0.97 |
| diffuse = 1.5 | 1.4 | +0.00 | +0.92 | +0.00 | +0.00 | 0.96 |

## substrate

- Meaning: uniform: one force everywhere from the mean motion; spatial: each node pushes near itself.
- Unit: choice. Default: spatial. Values in the clips: uniform / spatial.
- Reading: Uniform applies the mean motion everywhere, so the sphere feels the gesture wherever it is; spatial only where the nodes are, so a sphere far from the body feels less.

### pose motion

Motion: pose (33 nodes): both hands up 1-2 s, down 3-4 s.

<video controls loop muted src="/clips/substrate-pose.mp4"></video>

| value | peak \|F\| | y min | y max | x min | x max | path |
|---|---|---|---|---|---|---|
| substrate = uniform | 5.4 | -0.01 | +0.92 | +0.00 | +0.00 | 2.04 |
| substrate = spatial  (default) | 1.4 | +0.00 | +0.92 | +0.00 | +0.00 | 0.97 |

## c

- Meaning: wave speed: how fast a push spreads through the cube as a wave; 0 = no propagation.
- Unit: half-sides/s. Default: 0.4. Values in the clips: 0.0 / 0.4 / 1.5.
- Reading: Wave speed lets the medium carry the disturbance away from the nodes: a fast medium (1.5) spreads and weakens the push at the sphere; 0 keeps it local. Spatial substrate.

### hand motion

Motion: hand (21 nodes): sweep to image-right 1-1.6 s, back 3-3.6 s (mirror on: the sphere goes left first).

<video controls loop muted src="/clips/c-hand.mp4"></video>

| value | peak \|F\| | y min | y max | x min | x max | path |
|---|---|---|---|---|---|---|
| c = 0 | 5.4 | +0.00 | +0.00 | -0.92 | +0.00 | 1.43 |
| c = 0.4  (default) | 4.1 | +0.00 | +0.00 | -0.92 | +0.00 | 1.72 |
| c = 1.5 | 0.7 | +0.00 | +0.00 | -0.52 | +0.00 | 0.63 |

## mouth

- Meaning: face only: an open mouth multiplies kappa by 1 to 3.
- Unit: switch. Default: off. Values in the clips: off / on.
- Reading: An open mouth (jawOpen 0.8 during the nod) raises kappa to 2.6 times; the clip shows the larger force.

### face motion

Motion: face (23 nodes): nod 1-1.8 s, shake 3-4 s.

<video controls loop muted src="/clips/mouth-face.mp4"></video>

| value | peak \|F\| | y min | y max | x min | x max | path |
|---|---|---|---|---|---|---|
| mouth = off  (default) | 1.7 | -0.36 | +0.00 | -0.17 | +0.00 | 0.68 |
| mouth = on | 4.3 | -0.92 | +0.00 | -0.07 | +0.00 | 1.39 |

## dynamics

- Meaning: first: the field follows the drive and forgets in tau_s; second: a medium with inertia, so repeated gestures build up.
- Unit: choice. Default: second. Values in the clips: first / second.
- Reading: First order tracks the gesture and is flat from swipe to swipe (about 2.7 to 3.4 in the table); second order starts slower and builds up (0.8 to 5.5): repeated swipes accumulate.

### swipes motion

Motion: hand (21 nodes): four swipes to image-right, 0.25 s out and 0.75 s back, one per second from 0.5 s.

<video controls loop muted src="/clips/dynamics-swipes.mp4"></video>

| value | peak \|F\| | y min | y max | x min | x max | path | peak \|F\| in swipes 1 / 2 / 3 / 4 |
|---|---|---|---|---|---|---|---|
| dynamics = first | 3.5 | +0.00 | +0.00 | -0.14 | +0.92 | 1.46 | 2.6 / 3.2 / 3.3 / 3.4 |
| dynamics = second  (default) | 6.3 | +0.00 | +0.00 | -0.14 | +0.92 | 1.38 | 0.8 / 3.2 / 4.8 / 5.5 |

## rho

- Meaning: inertia of the medium: larger = slower to start and to stop, repeated swipes accumulate more; 0 is the first-order law.
- Unit: s. Default: 0.5. Values in the clips: 0.0 / 0.5 / 2.0.
- Reading: More inertia delays the response and lets repeated swipes keep adding (rho 2: 0.3 to 4.8); rho 0 is exactly the first-order law.

### swipes motion

Motion: hand (21 nodes): four swipes to image-right, 0.25 s out and 0.75 s back, one per second from 0.5 s.

<video controls loop muted src="/clips/rho-swipes.mp4"></video>

| value | peak \|F\| | y min | y max | x min | x max | path | peak \|F\| in swipes 1 / 2 / 3 / 4 |
|---|---|---|---|---|---|---|---|
| rho = 0 | 3.5 | +0.00 | +0.00 | -0.14 | +0.92 | 1.46 | 2.6 / 3.2 / 3.3 / 3.4 |
| rho = 0.5  (default) | 6.3 | +0.00 | +0.00 | -0.14 | +0.92 | 1.38 | 0.8 / 3.2 / 4.8 / 5.5 |
| rho = 2 | 5.8 | +0.00 | +0.00 | -0.06 | +0.92 | 1.17 | 0.3 / 1.4 / 3.1 / 4.8 |

## gamma_s

- Meaning: damping of the medium: momentum dies out in rho / gamma_s seconds; a steady drive moves the field at kappa / gamma_s.
- Unit: 1/s. Default: 1. Values in the clips: 0.5 / 1.0 / 3.0.
- Reading: Less damping lets momentum survive between swipes, so the build-up is larger (0.5: up to 7.2); more damping flattens it.

### swipes motion

Motion: hand (21 nodes): four swipes to image-right, 0.25 s out and 0.75 s back, one per second from 0.5 s.

<video controls loop muted src="/clips/gamma_s-swipes.mp4"></video>

| value | peak \|F\| | y min | y max | x min | x max | path | peak \|F\| in swipes 1 / 2 / 3 / 4 |
|---|---|---|---|---|---|---|---|
| gamma_s = 0.5 | 7.6 | +0.00 | +0.00 | -0.18 | +0.92 | 1.48 | 1.0 / 4.4 / 6.7 / 7.2 |
| gamma_s = 1  (default) | 6.3 | +0.00 | +0.00 | -0.14 | +0.92 | 1.38 | 0.8 / 3.2 / 4.8 / 5.5 |
| gamma_s = 3 | 3.5 | +0.00 | +0.00 | -0.07 | +0.92 | 1.16 | 0.6 / 1.6 / 2.4 / 3.0 |

## k_s

- Meaning: restoring pull toward zero: 0 = free momentum, the field may drift on; larger = it relaxes back sooner and builds up less.
- Unit: 1/s. Default: 0.6. Values in the clips: 0.0 / 0.6 / 3.0.
- Reading: Restoring pulls the field back to zero: with k_s 0 momentum is free and keeps growing (up to 12.6 here); with 3 the field relaxes and no build-up is seen. Uniform substrate in these clips.

### swipes motion

Motion: hand (21 nodes): four swipes to image-right, 0.25 s out and 0.75 s back, one per second from 0.5 s.

<video controls loop muted src="/clips/k_s-swipes.mp4"></video>

| value | peak \|F\| | y min | y max | x min | x max | path | peak \|F\| in swipes 1 / 2 / 3 / 4 |
|---|---|---|---|---|---|---|---|
| k_s = 0 | 12.6 | +0.00 | +0.00 | -0.15 | +0.92 | 1.41 | 0.9 / 3.5 / 6.8 / 10.2 |
| k_s = 0.6  (default) | 6.3 | +0.00 | +0.00 | -0.14 | +0.92 | 1.38 | 0.8 / 3.2 / 4.8 / 5.5 |
| k_s = 3 | 2.0 | +0.00 | +0.00 | -0.10 | +0.92 | 1.25 | 1.1 / 1.7 / 1.9 / 1.5 |
