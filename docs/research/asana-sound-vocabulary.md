---
nav: "Pose sonification"
date: 2026-12-27
parent: research/index
status: proposal
---

# Inquiry: pose-graph sonification and gravity-aware graph diffusion

**Status: proposal, exploratory.** Independent sidequest from Nicklas. No implementation is authorized yet; this page scopes the mathematical model, audio mapping, standalone app boundary, and open questions.

## Core idea

Turn a live kinematic pose graph directly into sound — without needing a discrete pose classifier first — by combining two mechanisms:

1. **Per-node kinematic state → independent sound sources.** Each node $i$ on the pose graph acts as its own audio voice, driven by its local kinematic state up to **3rd temporal order** (position, velocity, acceleration, jerk).
2. **Gravity-aware graph diffusion ("kundalini" energy field).** A chosen source node injects energy that diffuses across the pose graph via a gravity-biased graph Laplacian, shaping how the nodes play back.

Yoga asanas and vinyasa sequences are **not required** for the core system; they can serve later as a structured **test / dev set** for repeatable playback and evaluation.

## 1. Per-node kinematic state → frequency & modulation

- **Input:** timestamped 3D (or 2D+depth) node positions $x_i(t)$ with visibility mask $\text{ok}_i(t)$ and graph edges $E$ (e.g. `mp_pose33`, though the model is graph-agnostic).
- **Temporal state (up to 3rd order):** per node $i$, estimate smoothed position $x_i$, velocity $v_i = \dot{x}_i$, acceleration $a_i = \ddot{x}_i$, and jerk $j_i = \dddot{x}_i$ (filtered so differentiation does not amplify detector jitter).
- **Initial audio mapping (starting point, open to play with):**
  - Faster motion / higher acceleration maps to **higher frequency**: e.g. $f_i = f_0 + k_v \|v_i\| + k_a \|a_i\|$ (or log-frequency / musical-scale quantised variants to try by ear).
  - Higher temporal orders ($\|a_i\|$, $\|j_i\|$) can either contribute directly to pitch or act as **modulating effects** (e.g. FM depth, harmonic brightness, filter cutoff, shimmer).

## 2. Gravity-aware graph diffusion

- **Gravity vector field:** world-frame unit vector $g$ pointing down.
- **Kundalini source node $s(t)$:** either fixed by arbitrary choice (e.g. pelvis/spine base, wrist, head) or dynamic — e.g. **the highest node along $-g$ at any instant**:
  $$s(t) = \arg\max_{i:\,\text{ok}_i} (-g \cdot x_i(t))$$
- **Gravity-biased graph Laplacian $L_g$:** energy $e(t) \in \mathbb{R}^N$ flows along graph edges $(i, j) \in E$ with conductance weighted by edge alignment with gravity (downward edges conduct more strongly than upward edges, controlled by a bias parameter $\beta \ge 0$):
  $$w_{i \to j} = w_0 \exp\!\left(\beta\, g \cdot \frac{x_j - x_i}{\|x_j - x_i\| + \varepsilon}\right)$$
  with directed/weighted out-degree Laplacian $(L_g e)_i = \sum_j w_{i \to j} e_i - \sum_j w_{j \to i} e_j$ (reducing to the standard symmetric Laplacian when $\beta = 0$).
- **Diffusion ODE:**
  $$\frac{de}{dt} = -D\, L_g e - \lambda e + u_s(t)$$
  where $D > 0$ is diffusivity, $\lambda > 0$ is decay/damping so energy settles when motion stops, and $u_s(t)$ injects energy at the source node $s(t)$ (constant or proportional to source/body motion).
- **Coupling $e_i(t)$ to node playback (open to experiment):**
  - Candidate starting points: $e_i(t)$ controls **node gain / loudness** (so sound cascades down the body from the highest node), voice gating/envelope, harmonic richness, or reverb/stereo spread.

## 3. Standalone app boundary & multi-camera path

- **Independent application first:** self-contained Python app using `sounddevice` for low-latency real-time audio synthesis and a lightweight live visualiser showing the pose graph, active source node $s(t)$, per-node energy $e_i(t)$, and active voice frequencies.
- **Clean input contract:** `(t, X (N, 3), ok (N,), edges)` — decoupled from sensing and inference (`AGENTS.md`).
  - **Now:** single webcam (`mp_pose33`) or replay from recorded pose logs / synthetic test trajectories.
  - **Later:** plug directly into Kinetic Computing's calibrated multi-camera 3D `mp_pose33` stream (`UnifiedStream` / `MultiFuser3D`), which will help significantly in low light and under self-occlusion.

## 4. Role of yoga asanas (optional test / dev set)

- Recorded or synthetic asana holds and vinyasa transitions (e.g. Surya Namaskar A) make a clean, repeatable **dev / test set**: they shift which node is highest ($s(t)$ moves between hands, head, hips, and feet), vary limb speeds smoothly, and let us audition different $(f, D, \beta, \lambda)$ mappings reproducibly without standing in front of the camera every time.

## Smallest first prototype (proposal)

1. Implement the pure math core: smoothed 3rd-order per-node kinematics $(x, v, a, j)$ + gravity-aware Laplacian diffusion $e(t)$ on any `(X, ok, edges)`.
2. Build a minimal `sounddevice` multi-voice additive/FM synth bank (one voice per node, smooth parameter slewing so there are no clicks).
3. Wire a standalone viewer + live single-webcam `mp_pose33` input (plus replay mode for synthetic/logged sequences) with controls for $\beta$ (gravity bias), $D$ (diffusivity), $\lambda$ (decay), and source mode (`highest` vs fixed node).

## Open questions

1. **Voice density:** One oscillator per node on all 33 `mp_pose33` nodes, or start with a cleaner subset (e.g. 12–15 major joints: head, shoulders, elbows, wrists, hips, knees, ankles) so the mix stays musical and readable?
2. **Pitch space:** Continuous frequency mapping (e.g. 110–880 Hz), or soft-quantised to a harmonic series / scale?
3. **Energy-to-sound coupling:** Start with $e_i(t)$ driving **amplitude (gain)** of each node's voice, or also modulating filter/timbre?
4. **Source injection $u_s(t)$:** Constant trickle at the highest node (so holding a pose still resonates downward), or gated/scaled by motion so stillness is silent?
5. **Where to live:** A standalone module under this repo (e.g. `src/kineticcomputing/sonify/`) or an independent repo/directory?
