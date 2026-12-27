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
- **Initial audio mapping (principled, physically buildable starting point):**
  - **Stillness = silence; transitions = sound.** Motion/acceleration excites the voices (e.g. acceleration $\|a_i\|$ or energy-like excitation $\propto m_i \|a_i\|$, $\frac{1}{2} m_i \|v_i\|^2$). When the body is still, excitation drops to zero.
  - **Acceleration / energy → frequency:** higher acceleration / energy maps to higher frequency (e.g. $f_i = f_0 + k_a \|a_i\|$ or log-frequency mapping; velocity $\|v_i\|$ and jerk $\|j_i\|$ can contribute to pitch or modulate timbre/brightness).
  - **Settling into a pose → frequency-aware cave reverberation:** once motion stops and you settle into a pose, dry excitation ceases and the sound decays through a **cave-like reverberator with frequency-dependent dissipation** (e.g. a Feedback Delay Network with lowpass damping in each feedback loop, giving frequency-dependent decay time $RT_{60}(f)$ — higher frequencies dissipate faster while lower frequencies linger in longer tails, making the dissipation audible by pitch).

## 2. Gravity-aware graph diffusion *(Phase 2 — documented, deferred from initial prototype)*

- **Gravity vector field:** world-frame unit vector $g$ pointing down.
- **Kundalini source node $s(t)$:** candidate rules to explore once Phase 1 stateful playback is working:
  - Fixed / randomly selected node,
  - Dynamic **highest node along $-g$** at any instant:
    $$s(t) = \arg\max_{i:\,\text{ok}_i} (-g \cdot x_i(t))$$
  - **Last node still ringing** (typically the lowest-frequency voice, since frequency-aware dissipation gives lower frequencies the longest tail — linking the acoustic tail directly back into the graph source).
- **Gravity-biased graph Laplacian $L_g$:** energy $e(t) \in \mathbb{R}^N$ flows along graph edges $(i, j) \in E$ with conductance weighted by edge alignment with gravity (downward edges conduct more strongly than upward edges, controlled by a bias parameter $\beta \ge 0$):
  $$w_{i \to j} = w_0 \exp\!\left(\beta\, g \cdot \frac{x_j - x_i}{\|x_j - x_i\| + \varepsilon}\right)$$
  with directed/weighted out-degree Laplacian $(L_g e)_i = \sum_j w_{i \to j} e_i - \sum_j w_{j \to i} e_j$ (reducing to the standard symmetric Laplacian when $\beta = 0$).
- **Diffusion ODE:**
  $$\frac{de}{dt} = -D\, L_g e - \lambda e + u_s(t)$$
  where $D > 0$ is diffusivity, $\lambda > 0$ is decay/damping so energy settles to zero when motion stops, and $u_s(t)$ injects energy at the source node $s(t)$ driven by motion/acceleration (so stillness naturally decays to silence rather than droning).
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

**Phase 1 — stateful per-node playback + cave reverb (build first):**

1. Implement the pure kinematic core: smoothed per-node state up to 3rd temporal order $(x, v, a, j)$ on any `(t, X, ok, edges)` stream.
2. Build a minimal `sounddevice` multi-voice synth bank (one voice per node, smooth parameter slewing so there are no clicks; stillness = silence, acceleration/energy → excitation & frequency) feeding a **frequency-damped cave reverb** (small FDN with per-delay lowpass damping so $RT_{60}(f)$ is shorter for high frequencies and longer for low frequencies).
3. Wire a standalone viewer + live single-webcam `mp_pose33` input (plus replay mode for synthetic/logged sequences) with controls for frequency mapping and reverb decay/damping.

**Phase 2 — gravity-aware graph diffusion (next in line):**

4. Add the gravity-biased Laplacian $L_g$ diffusion field $e(t)$ with selectable source $s(t)$ (`highest`, fixed/random, or last-ringing/lowest-frequency node) and controls for $\beta$ (gravity bias), $D$ (diffusivity), and $\lambda$ (decay).

## Open questions

1. **Voice density:** One oscillator per node on all 33 `mp_pose33` nodes, or start with a cleaner subset (e.g. 12–15 major joints: head, shoulders, elbows, wrists, hips, knees, ankles) so the mix stays musical and readable?
2. **Pitch space:** Continuous frequency mapping (e.g. 110–880 Hz), or soft-quantised to a harmonic series / scale?
3. **Energy-to-sound coupling:** Start with $e_i(t)$ driving **amplitude (gain)** of each node's voice, or also modulating filter/timbre?
4. **Where to live:** A standalone module under this repo (e.g. `src/kineticcomputing/sonify/`) or an independent repo/directory?
