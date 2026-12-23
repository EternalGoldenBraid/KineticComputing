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
| kappa = 2 | 0.5 | +0.00 | +0.24 | +0.00 | +0.00 | 0.28 |
| kappa = 8  (default) | 1.8 | +0.00 | +0.80 | +0.00 | +0.00 | 0.80 |
| kappa = 24 | 3.3 | +0.00 | +0.92 | +0.00 | +0.00 | 1.21 |

### hand motion

Motion: hand (21 nodes): sweep to image-right 1-1.6 s, back 3-3.6 s (mirror on: the sphere goes left first).

<video controls loop muted src="/clips/kappa-hand.mp4"></video>

| value | peak \|F\| | y min | y max | x min | x max | path |
|---|---|---|---|---|---|---|
| kappa = 2 | 1.6 | +0.00 | +0.00 | -0.82 | +0.00 | 0.85 |
| kappa = 8  (default) | 5.8 | +0.00 | +0.00 | -0.92 | +0.66 | 2.58 |
| kappa = 24 | 12.4 | +0.00 | +0.00 | -0.92 | +0.92 | 3.59 |

### face motion

Motion: face (23 nodes): nod 1-1.8 s, shake 3-4 s.

<video controls loop muted src="/clips/kappa-face.mp4"></video>

| value | peak \|F\| | y min | y max | x min | x max | path |
|---|---|---|---|---|---|---|
| kappa = 2 | 0.8 | -0.12 | +0.00 | -0.08 | +0.00 | 0.29 |
| kappa = 8  (default) | 3.2 | -0.54 | +0.00 | -0.15 | +0.00 | 0.73 |
| kappa = 24 | 9.3 | -0.92 | +0.48 | -0.82 | +0.00 | 2.81 |

## tau_s

- Meaning: how long the field remembers a gesture: larger = longer glide.
- Unit: s. Default: 0.6. Values in the clips: 0.2 / 0.6 / 2.0.
- Reading: Longer memory gives a larger and longer push from the same gesture; the opposite motion later has to undo a larger stored momentum.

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
| sigma = 0.1 | 0.5 | +0.00 | +0.20 | +0.00 | +0.00 | 0.20 |
| sigma = 0.3  (default) | 1.8 | +0.00 | +0.80 | +0.00 | +0.00 | 0.80 |
| sigma = 0.8 | 3.0 | -0.03 | +0.92 | +0.00 | +0.00 | 2.04 |

### hand motion

Motion: hand (21 nodes): sweep to image-right 1-1.6 s, back 3-3.6 s (mirror on: the sphere goes left first).

<video controls loop muted src="/clips/sigma-hand.mp4"></video>

| value | peak \|F\| | y min | y max | x min | x max | path |
|---|---|---|---|---|---|---|
| sigma = 0.1 | 1.0 | +0.00 | +0.00 | -0.59 | +0.00 | 0.59 |
| sigma = 0.3  (default) | 5.8 | +0.00 | +0.00 | -0.92 | +0.66 | 2.58 |
| sigma = 0.8 | 8.2 | +0.00 | +0.00 | -0.92 | +0.92 | 3.43 |

### face motion

Motion: face (23 nodes): nod 1-1.8 s, shake 3-4 s.

<video controls loop muted src="/clips/sigma-face.mp4"></video>

| value | peak \|F\| | y min | y max | x min | x max | path |
|---|---|---|---|---|---|---|
| sigma = 0.1 | 0.6 | -0.09 | +0.00 | -0.07 | +0.00 | 0.21 |
| sigma = 0.3  (default) | 3.2 | -0.54 | +0.00 | -0.15 | +0.00 | 0.73 |
| sigma = 0.8 | 4.5 | -0.69 | +0.00 | -0.41 | +0.00 | 1.40 |

## diffuse

- Meaning: how fast the field smooths out: larger = blurrier field.
- Unit: 1/s. Default: 0.3. Values in the clips: 0.0 / 0.3 / 1.5.
- Reading: In these motions the effect is small (peak force and path agree within a few percent): diffusion mostly blurs fine structure of the field.

### pose motion

Motion: pose (33 nodes): both hands up 1-2 s, down 3-4 s.

<video controls loop muted src="/clips/diffuse-pose.mp4"></video>

| value | peak \|F\| | y min | y max | x min | x max | path |
|---|---|---|---|---|---|---|
| diffuse = 0 | 1.9 | +0.00 | +0.80 | +0.00 | +0.00 | 0.80 |
| diffuse = 0.3  (default) | 1.8 | +0.00 | +0.80 | +0.00 | +0.00 | 0.80 |
| diffuse = 1.5 | 1.8 | +0.00 | +0.79 | +0.00 | +0.00 | 0.79 |

## substrate

- Meaning: uniform: one force everywhere from the mean motion; spatial: each node pushes near itself.
- Unit: choice. Default: spatial. Values in the clips: uniform / spatial.
- Reading: Uniform applies the mean motion everywhere, so the sphere feels the gesture wherever it is; spatial only where the nodes are, so a sphere far from the body feels less.

### pose motion

Motion: pose (33 nodes): both hands up 1-2 s, down 3-4 s.

<video controls loop muted src="/clips/substrate-pose.mp4"></video>

| value | peak \|F\| | y min | y max | x min | x max | path |
|---|---|---|---|---|---|---|
| substrate = uniform | 3.8 | -0.92 | +0.92 | +0.00 | +0.00 | 2.98 |
| substrate = spatial  (default) | 1.8 | +0.00 | +0.80 | +0.00 | +0.00 | 0.80 |

## mouth

- Meaning: face only: an open mouth multiplies kappa by 1 to 3.
- Unit: switch. Default: off. Values in the clips: off / on.
- Reading: An open mouth (jawOpen 0.8 during the nod) raises kappa to 2.6 times; the clip shows the larger force.

### face motion

Motion: face (23 nodes): nod 1-1.8 s, shake 3-4 s.

<video controls loop muted src="/clips/mouth-face.mp4"></video>

| value | peak \|F\| | y min | y max | x min | x max | path |
|---|---|---|---|---|---|---|
| mouth = off  (default) | 3.2 | -0.54 | +0.00 | -0.15 | +0.00 | 0.73 |
| mouth = on | 8.2 | -0.92 | +0.07 | -0.32 | +0.00 | 2.09 |
