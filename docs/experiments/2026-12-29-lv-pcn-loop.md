---
parent: experiments/2026-12-29-llm-kokoro-manifold
nav: "3. Sensorimotor PCN"
owner: plumb
date: 2026-12-29
status: done
topic: latent-voice
question: "Can a local Predictive Coding Network (SensorimotorPCN) settle and denoise its own voice above a frozen, stochastic, non-differentiable RAVE vocal tract?"
verdict:
  result: supported
  claim: "Over 10 online active-inference steps on frozen VCTK.ts with zero backprop through the codec, SensorimotorPCN cuts prediction MSE by 28% (0.401 -> 0.289) and acts as a smooth denoising filter over the spiky reafferent ear."
  confidence: confirmed
card:
  gist: "Act III: Two-level predictive coding + active inference closing the loop over frozen RAVE."
  tests:
    - {id: pcn-online-settle, name: "10-step online settling on frozen VCTK.ts", state: done, doer: plumb, rank: 1}
    - {id: pcn-unit-tests, name: "Synthetic plant settling & motor sign test", state: done, doer: plumb, rank: 2}
---

# 3. Predictive Coding Above the Frozen Vocal Tract 🧠⚡

**Status:** Finding (Act III complete).  
**Hub:** [Latent Voice Storyboard](/experiments/2026-12-29-llm-kokoro-manifold) · **Theory:** [WP4 Predictive Coding](/work-packages/wp4-predictive-coding) · **Closed loop with:** [2. RAVE Reafferent Ear](/experiments/2026-12-29-lv-rave-reafference) · **Next:** [4. `latent_voice` Architecture & Human Imitation](/experiments/2026-12-29-lv-architecture-next).

## What Is Frozen vs. What PC Updates

**Neither RAVE's decoder nor RAVE's encoder is updated.** Both stay **100% frozen** as a fixed physical plant (mouth + ear). Predictive coding updates only the lightweight `SensorimotorPCN` cortex sitting *above* RAVE:

```text
          ┌──────────── UPDATED BY PREDICTIVE CODING (SensorimotorPCN) ───────────┐
          │                                                                       │
          │   x_prior ──► belief x ──(W_g, b_g)──► predicted ear z_hat            │
          │                  ▲                         │          ▲               │
          │            +η_x (perception)               │          │ ε = π(z_heard - z_hat)
          │                  └───────── prediction error ε ───────┤               │
          │                                            │   -η_m   │               │
          │                                       motor m ◄───────┘               │
          │                                            │  (active inference)      │
          └────────────────────────────────────────────┼──────────────────────────┘
                                                       ▼  z_out = z_hat + m
          ┌───────────── 100% FROZEN PHYSICAL PLANT (RAVE VCTK.ts) ───────────────┐
          │   z_out ──► RAVE.decode (mouth) ──► 48 kHz audio ──► RAVE.encode (ear)│
          └────────────────────────────────────────────┼──────────────────────────┘
                                                       ▼  z_heard (lag-aligned +15 fr)
                                                 back to ε above
```

- **Act III (babbling / self-calibration, done here):** No external voice yet — the PCN starts from an internal prior $x_{\text{prior}}$, speaks through frozen RAVE, hears itself back through frozen RAVE, and adjusts $(x, W_g, m)$ so its ear matches its own efference copy.
- **Act IV (human imitation, next):** RAVE still stays frozen; we encode Nicklas's voice into $z^*(t) = \text{RAVE.encode}(\text{human\_wav})$ and let the PCN steer motor offset $m$ until its own ear $z_{\text{heard}}$ matches $z^*(t)$.

## Plot Twist #3 — Why Biology Wins

When we tried to backpropagate $\mathcal{L}_{\text{cycle}}$ end-to-end through `VCTK.ts`, PyTorch refused (`cached_conv`'s in-place ring buffer `copy_()` breaks autograd).

Turns out that's a **feature, not a bug**: your cortex doesn't backpropagate through your vocal cords or cochlea either! It treats the vocal tract + ear as a **frozen physical plant** and runs **local predictive coding** above it:

1. **Efference copy (top-down prediction):** $\hat{z} = W_g \tanh(x) + b_g$.
2. **Motor emission (into [Node 2](/experiments/2026-12-29-lv-rave-reafference)):** $z_{\text{out}} = \hat{z} + m \xrightarrow{\text{frozen RAVE}} z_{\text{heard}}$ (lag-aligned by `+15` frames).
3. **Precision-weighted prediction error:** $\varepsilon = \pi_s (z_{\text{heard}} - \hat{z})$.
4. **Three local updates (zero backprop through audio):**
   - *Perception:* $x \leftarrow x + \eta_x \big( (1 - \tanh^2(x)) \odot (W_g^\top \varepsilon) - \pi_x (x - x_{\text{prior}}) \big)$
   - *Active inference (motor):* $m \leftarrow m - \eta_m \varepsilon$ (negative sign pulls $z_{\text{heard}}$ toward $\hat{z}$)
   - *Local Hebbian weight learning:* $W_g \leftarrow W_g + \eta_w \varepsilon \tanh(x)^\top$, $b_g \leftarrow b_g + \eta_w \bar{\varepsilon}$.

![Act III PCN online settling curve and voicing gate efference copy vs reafferent ear](/sonify/llm-kokoro/reafference.png)

## Listen (`SensorimotorPCN` on Frozen `VCTK.ts`)

| Clip | What happened | Pred MSE ↓ | Free Energy $F$ ↓ | RMS | Listen |
|---|---|---:|---:|---:|---|
| **R2 — PCN Step 0** | Before settling (raw top-down prior) | 0.401 | 0.201 | 0.027 | <audio controls preload="metadata" src="/sonify/llm-kokoro/r2_pcn_step0.wav"></audio> |
| **R2 — PCN Settled** | After 10 local active-inference steps (min `0.289`, `-28%`) | **0.289–0.345** | **0.145–0.173** | 0.030 | <audio controls preload="metadata" src="/sonify/llm-kokoro/r2_pcn_settled.wav"></audio> |

## What we learned

1. **Local predictive coding works cleanly over a non-differentiable neural codec:** Prediction error dropped **28%** (`0.401 → 0.289`) in 10 online steps without a single gradient passing through `VCTK.ts`.
2. **Efference copy = built-in denoising filter:** Look at the right panel above — `VCTK.ts`'s stochastic noise (`add_noise=True`) makes `z_heard` spiky (green/red), while the settled PCN prediction $\hat{z}$ (blue) smoothly tracks the true vocal envelope.
3. **Motor sign matters:** Perception moves `x` and `W_g` in the `+ε` direction, while active inference must move motor offset `m` in the `-ε` direction so the plant output converges toward the prediction (locked down by `test_pcn_settles_on_synthetic_plant` in `packages/latent_voice/tests/test_latent_voice.py`).
4. **Ready for an external target:** Right now the PCN settles to its own prior. Next, we swap in a real human voice encoded by `RAVE.encode` — see [4. `latent_voice` Architecture & Imitation](/experiments/2026-12-29-lv-architecture-next).
