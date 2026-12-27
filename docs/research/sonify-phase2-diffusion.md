---
nav: "Sonify Phase 2: diffusion"
date: 2026-12-27
parent: research/asana-sound-vocabulary
status: proposal
---

# Phase 2: Gravity-aware graph diffusion for pose sonification

**Status: proposal, first-step spec.** Companion to [Pose sonification](/research/asana-sound-vocabulary). We do not need to lock in the end state up front; this page frames the mathematical starting point and the smallest step to implement and audition.

## 1. Why diffusion — and why time + space?

In Phase 1, each joint on the pose graph (`mp_pose33`, `hand21`, `face10`) drives its own independent voice from its local acceleration. That already makes stillness silent and transitions audible, and lets us hear single-camera noise vs. smooth motion.

In Phase 2, we couple the nodes through a **spatial graph Laplacian acting as a differential operator in time**.

- Let $G = (V, E)$ be the active skeleton with node positions $x_i(t) \in \mathbb{R}^3$ and visibility mask $\text{ok}_i(t)$.
- Let $L_g(t)$ be the **gravity-aware spatial Laplacian** over $G$ at time $t$ (built from the current edge geometry and gravity vector $\hat{\mathbf{g}}$ pointing down).
- A scalar energy field $e(t) \in \mathbb{R}^N$ (or a diffused node state) evolves continuously in time via the heat / diffusion PDE on the moving graph:

$$\frac{de}{dt} = -D\, L_g(t)\, e(t) - \lambda\, e(t) + u(t)$$

where:
- $D \ge 0$ is the **diffusivity** (controls how fast excitation spreads across the skeleton),
- $\lambda > 0$ is the **dissipation / decay** rate,
- $u(t) \in \mathbb{R}^N$ is the **external excitation** injected by motion (e.g. per-node acceleration energy, or a designated source node $s(t)$).

**What this gives us naturally:**
- Even while the body is **stationary**, the spatial Laplacian keeps diffusing $e(t)$ forward in time, relaxing toward the graph's dominant low-frequency mode (or decaying to silence when $u(t) = 0$).
- When the **pose changes**, the geometry of $L_g(t)$ shifts with it — so the stationary mode and flow pathways change with the posture itself.

## 2. Gravity-aware edge weights $L_g(t)$

For each visible edge $(i, j) \in E$ with unit direction $\hat{d}_{ij} = \frac{x_j - x_i}{\|x_j - x_i\|}$ and gravity unit vector $\hat{\mathbf{g}}$ (pointing down):

- **Baseline symmetric weights** (standard heat diffusion along the skeleton): $w_{ij} = 1 / \max(\|x_j - x_i\|, \epsilon)$ or uniform $w_{ij} = 1$.
- **Gravity bias $\beta$:** bias flow along or against gravity via $w_{i \to j} = w_{ij}\,\exp\!\big(\beta\, \hat{d}_{ij} \cdot \hat{\mathbf{g}}\big)$ (yielding a directed / drift-diffusion Laplacian $L_g = D_{\text{out}} - W_g$).
  - $\beta = 0$: pure isotropic graph diffusion (reduces to the standard symmetric Laplacian $L$).
  - $\beta > 0$: energy flows preferentially **downward** (settling toward lower joints like hips/ankles).
  - $\beta < 0$: energy flows preferentially **upward** (rising toward elevated hands/head).

*(Alternative to test: keep $L$ symmetric and add a gravity potential $V_i = \beta\, (x_i \cdot \hat{\mathbf{g}})$ as a diagonal Schrödinger/Fokker–Planck term $(L + \operatorname{diag}(V))\, e$, which guarantees real eigenvalues and a clean stationary ground-state mode for any pose.)*

## 3. Opposing gravity & "spectral lift" *(Step 0 — wired in before diffusion)*

- **Implemented pre-diffusion (`src/kineticcomputing/sonify/kinematics.py`, `app.py`):** Before coupling nodes via the Laplacian, each node's acceleration is projected onto the upward axis $-\hat{\mathbf{g}}$ via $c_i = (\mathbf{a}_i \cdot (-\hat{\mathbf{g}})) / \|\mathbf{a}_i\| \in [-1, +1]$. With tunable `gravity_bias` $\gamma \in [0, 1]$ (default `0.6`, live hotkey `D`/`d`, CLI `--gravity-bias`):
  - **Spectral axis:** $s_i = s_{\text{base}, i}^{\,\exp(-\gamma\, c_i)}$ shifts ascending / opposing-gravity acceleration ($c_i > 0$, storing potential energy) toward higher frequencies and descending acceleration ($c_i < 0$, releasing potential energy) toward lower frequencies, while leaving purely horizontal motion ($c_i = 0$) and stillness ($s_{\text{base}} = 0$) invariant.
  - **Imbued energy:** $g_i = \operatorname{clip}\!\big(\tanh(u_i)\,(1 + 0.35\,\gamma\, c_i),\, 0,\, 1\big)$ gives ascending motion brighter energy and descent a softer, deeper release.
- **The push-vs-fall ambiguity:** from pure kinematics $(x, v, a)$, it is still hard to tell whether downward acceleration is active muscular push along gravity or simply falling at the mercy of gravity (especially without ground reaction forces or IMUs). Auditioning this directional bias live is the fastest way to feel what opposing-gravity terms add before layering on graph diffusion.

## 4. Stability & computational step size

With explicit Euler integration $e_{k+1} = e_k + \Delta t\big(-D L_g e_k - \lambda e_k + u_k\big)$, the step size $\Delta t$ is naturally bounded by the graph's largest eigenvalue (CFL stability condition):

$$\Delta t \le \frac{2}{D\,\lambda_{\max}(L_g) + \lambda}$$

where $\lambda_{\max}(L_g) \le 2 d_{\max}$ for normalized/bounded edge weights. In addition, tracking fast pose transitions requires $\Delta t$ small enough relative to the maximum observable kinematic change (render / capture rate).

To keep the prototype unconditionally stable across any user-chosen $D$ and $\Delta t$ (e.g. if $D$ is cranked high live):
- Either **sub-step** explicit updates using $n_{\text{sub}} = \lceil \Delta t / \Delta t_{\text{safe}} \rceil$, or
- Use a single **implicit Euler step** $(I + \Delta t (D L_g + \lambda I))\, e_{k+1} = e_k + \Delta t\, u_k$ — for $N \le 33$ nodes, solving a $33 \times 33$ linear system takes $< 0.05\,\text{ms}$ in NumPy and is unconditionally stable for any $D \ge 0$ and any $\Delta t > 0$.

## 5. Smallest first step *(implemented — `src/kineticcomputing/sonify/diffusion.py`)*

1. **Pure diffusion module (`src/kineticcomputing/sonify/diffusion.py`):**
   - Builds the mass-conserving directed gravity-biased transport Laplacian $L_g(t)$ for any `Skeleton` (`mp_pose33`, `hand21`, `face10`) given `(X, ok, edges)` and gravity $\hat{\mathbf{g}} = (0, -1, 0)$.
   - Steps $e(t)$ via unconditionally stable implicit Euler (M-matrix guarantee: $e \ge 0$, exact mass conservation when $\lambda = 0$) with runtime parameters:
     - `D` (`diffusivity`, default `0.4`, live `L`/`l`, CLI `--diffusivity`; `0.0` = Phase 1 independent nodes),
     - `paused` (live `P` play/pause so you can freeze or resume the energy cascade),
     - `beta` (`gravity_beta`, default `1.5`, CLI `--diffusion-beta`, `+` flows downward along gravity),
     - `decay` ($\lambda = 0.45$, dissipation rate).
2. **Coupling to voices & visuals (`app.py`):**
   - Lifting against gravity injects energy proportionally at moving nodes (`kinematic_injection`); holding still overhead (`u = 0`) lets the continuous diffusion PDE flow energy down the skeleton (wrists → elbows → shoulders → hips → legs), lowering wrist pitch while lighting up and voicing lower joints in stillness.
   - `map_energy_to_voices` maps $e_i(t)$ directly to per-node voice frequency and gain, rendered live on the pose graph and spectrogram.

## Open questions

1. **Symmetric potential vs. directed drift $L_g$:** Should our first step use the directed drift Laplacian $w_{i \to j} \propto e^{\beta \hat{d}_{ij}\cdot\hat{\mathbf{g}}}$ or the symmetric Fokker–Planck / potential form $L + \operatorname{diag}(\beta\, x_i \cdot \hat{\mathbf{g}})$ (or expose both as a toggle)?
2. **Source injection $u(t)$:** Inject local acceleration at every moving node ($u_i \propto \|a_i\|$), or also offer a single-node source $s(t)$ (e.g. highest node / argmax height) right away?
3. **State diffusion vs. energy diffusion:** Diffuse scalar excitation $e_i(t)$ only first, or also diffuse the frequency/kinematic state itself along the 0–1 cohesion slider?
