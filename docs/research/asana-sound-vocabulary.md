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
  - **Pitch space (runtime variable):** user-controllable between **continuous** frequency and **soft-quantised** grids — specifically equal division of the octave $2^{1/K}$ (e.g. $K = 12$ for $2^{1/12}$, or other $K$ to explore what division fits the body naturally) or a harmonic series, rather than a hardcoded Western scale.
  - **Settling into a pose → decay / reverberation:** once motion stops and you settle into a pose, excitation ceases and the sound decays out (e.g. a simple echo/reverb tail). Whether frequency-dependent dissipation arises naturally or matters is left as an observation to test by ear rather than engineered up front.

## 2. Gravity-aware graph diffusion *(Phase 2 — documented, deferred from initial prototype)*

- **Gravity vector field:** world-frame unit vector $g$ pointing down.
- **Kundalini source node $s(t)$:** candidate rules to explore once Phase 1 stateful playback is working:
  - Fixed / randomly selected node,
  - Dynamic **highest node along $-g$** at any instant:
    $$s(t) = \arg\max_{i:\,\text{ok}_i} (-g \cdot x_i(t))$$
  - **Last node still ringing** (if lower-frequency or slower-decaying nodes naturally linger longest, linking the acoustic tail back to the graph source).
- **Gravity-biased graph Laplacian $L_g$:** energy $e(t) \in \mathbb{R}^N$ flows along graph edges $(i, j) \in E$ with conductance weighted by edge alignment with gravity (downward edges conduct more strongly than upward edges, controlled by a bias parameter $\beta \ge 0$):
  $$w_{i \to j} = w_0 \exp\!\left(\beta\, g \cdot \frac{x_j - x_i}{\|x_j - x_i\| + \varepsilon}\right)$$
  with directed/weighted out-degree Laplacian $(L_g e)_i = \sum_j w_{i \to j} e_i - \sum_j w_{j \to i} e_j$ (reducing to the standard symmetric Laplacian when $\beta = 0$).
- **Diffusion ODE:**
  $$\frac{de}{dt} = -D\, L_g e - \lambda e + u_s(t)$$
  where $D > 0$ is diffusivity, $\lambda > 0$ is decay/damping so energy settles to zero when motion stops, and $u_s(t)$ injects energy at the source node $s(t)$ driven by motion/acceleration (so stillness naturally decays to silence rather than droning).
- **Continuous voice-density / cohesion spectrum (0–1 control):** applying graph diffusion to the per-node state itself (e.g. heat kernel $e^{-\tau L_g}$) turns voice density into a continuous parameter rather than a hardcoded node subset:
  - **Fully diffused ($\tau \to \infty$):** all nodes converge to the (gravity-weighted) mean state across the graph — effectively one collective voice tracking the mean state's acceleration.
  - **Undiffused ($\tau = 0$):** raw, unmixed per-node voices.
  - **In between:** neighbouring joints blend along the graph; the harmonious sweet spot likely sits somewhere in the middle (or depends on the movement).
- **Coupling $e_i(t)$ to node playback (open to experiment):**
  - Candidate starting points: $e_i(t)$ controls **node gain / loudness** (so sound cascades down the body from the source), voice gating/envelope, or state blending via the diffusion spectrum above.

## 3. Module boundary & multi-camera path

- **Standalone packaged module in this repo:** `src/kineticcomputing/sonify/` (`kineticcomputing.sonify`, runnable via its own entry point such as `kinetic-sonify`), using the existing `audio` (`sounddevice`) dependency group in `pyproject.toml`.
- **Reuse shared computational blocks, avoid blind duplication or over-constraining:** import existing graph definitions (`MP_POSE33`, etc.) and camera/pose capture blocks rather than re-implementing them, while keeping `sonify` cleanly packaged with a narrow public API so it — and the underlying pose-graph blocks — can be imported at the repo level or from outside this repository in the future.
- **Clean input contract:** `(t, X (N, 3), ok (N,), edges)` — decoupled from sensing and inference (`AGENTS.md`).
  - **Now:** single webcam (`mp_pose33`) or replay from recorded pose logs / synthetic test trajectories.
  - **Later:** plug directly into Kinetic Computing's calibrated multi-camera 3D stream (`UnifiedStream` / `MultiFuser3D`) and future IMUs. Combining independent sensors reduces net observation variance ($\sigma^2_{\text{fused}} < \sigma^2_{\text{single}}$) without over-smoothing away fast motion — while calibration remains the shared bottleneck with the main kinematic UI. Notably, sonification also acts as an **auditory diagnostic** for calibration and fusion quality: jitter, drift, or cross-view reprojection jumps become immediately audible ("brought to the ear") even when a visual trace looks superficially smooth.

## 4. Role of yoga asanas (optional test / dev set)

- Recorded or synthetic asana holds and vinyasa transitions (e.g. Surya Namaskar A) make a clean, repeatable **dev / test set**: they shift which node is highest ($s(t)$ moves between hands, head, hips, and feet), vary limb speeds smoothly, and let us audition different $(f, D, \beta, \lambda)$ mappings reproducibly without standing in front of the camera every time.

## Smallest first prototype (proposal)

**Phase 1 — stateful per-node playback + cave reverb (build first):**

1. Implement the pure kinematic core: smoothed per-node state up to 3rd temporal order $(x, v, a, j)$ on any `(t, X, ok, edges)` stream.
2. Build a minimal `sounddevice` multi-voice synth bank (one simple oscillator per node; stillness = silence, acceleration/energy → excitation & frequency) with a minimal decay/reverb tail — no premature acoustic engineering.
3. Wire a standalone viewer + live single-webcam `mp_pose33` input (plus replay mode for synthetic/logged sequences) so we can hear what actually arises and let any design flaws show.

**Phase 2 — gravity-aware graph diffusion (next in line — see [Phase 2 diffusion spec](/research/sonify-phase2-diffusion)):**

4. Add the gravity-biased Laplacian $L_g(t)$ temporal diffusion PDE $\dot{e} = -D L_g(t) e - \lambda e + u(t)$ with live controls for $D$ (diffusivity), $\beta$ (gravity bias), and $\lambda$ (decay), then investigate opposing-gravity spectral lift.

## Open questions

1. **Energy-to-sound coupling (Phase 2):** Start with $e_i(t)$ driving **amplitude (gain)** of each node's voice, or diffusing the kinematic state itself along the 0–1 cohesion spectrum?

*(Resolved: **stillness = silence**, transitions excite sound; **voice selection** is a runtime variable — default to major joints in Phase 1, continuous diffusion time $\tau$ in Phase 2; **pitch space** is a runtime variable — continuous or soft-quantised to $2^{1/K}$ EDO with configurable $K$ or harmonic series, not a hardcoded scale; **location** is a standalone packaged module `src/kineticcomputing/sonify/` reusing existing pose-graph/capture blocks.)*
