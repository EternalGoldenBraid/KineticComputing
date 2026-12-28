---
parent: experiments/2026-12-29-llm-kokoro-manifold
nav: "2. RAVE Reafferent Ear"
owner: plumb
date: 2026-12-29
status: done
topic: latent-voice
question: "Can a matched neural decode/encode pair (RAVE VCTK.ts) give an LLM a continuous latent ear, and is cycle-consistency L_cycle a valid self-supervised manifold meter?"
verdict:
  result: supported
  claim: "RAVE VCTK.ts provides a matched 8D voice/ear whose cycle loss L_cycle grows monotonically off-manifold (1.13 to 17.64), once its 15-frame (640 ms) causal cached_conv round-trip echo is compensated (corr_z0: -0.55 -> +0.69)."
  confidence: confirmed
card:
  gist: "Act II: Matched 48 kHz RAVE voice + ear, L_cycle manifold meter, and the 640 ms causal echo."
  tests:
    - {id: rave-cycle-meter, name: "L_cycle monotonic manifold meter", state: done, doer: plumb, rank: 1}
    - {id: rave-lag-align, name: "15-frame (640 ms) echo compensation", state: done, doer: plumb, rank: 2}
---

# 2. Opening the Ear: RAVE Self-Hearing & the 640 ms Echo 👂⏱️

**Status:** Finding (Act II complete).  
**Hub:** [Latent Voice Storyboard](/experiments/2026-12-29-llm-kokoro-manifold) · **From:** [1. Blind Kokoro Voice](/experiments/2026-12-29-lv-kokoro-blind) & [Speech Latent Spaces](/research/sonify-speech-latent-spaces) · **Feeds & receives motor loop from:** [3. Sensorimotor PCN](/experiments/2026-12-29-lv-pcn-loop) · **Code:** [4. `latent_voice` Architecture](/experiments/2026-12-29-lv-architecture-next) (`codecs/rave.py`, `loop.py`).

## Question

Instead of bolting a speech-to-text bottleneck onto the audio, can we give the LLM **sensory-motor symmetry** — speaking and hearing in the *exact same* continuous latent space?

- **Voice (efferent):** $z_{\text{out}}(t) \to \text{Dec} \to \text{waveform}$ (48 kHz).
- **Ear (afferent):** $\text{waveform} \to \text{Enc} \to z_{\text{heard}}(t) \in \mathbb{R}^8$.
- **Reafference / cycle residual:** $\mathcal{L}_{\text{cycle}} = \| \text{Enc}(\text{Dec}(z_{\text{out}})) - z_{\text{out}} \|^2$.

## Findings & Plot Twist #2

1. **$\mathcal{L}_{\text{cycle}}$ is a reference-free manifold meter:** Sweeping latent scale on `VCTK.ts` produces a clean monotonic curve with no labeled dataset: `scale 0.5 → 1.13`, `1.0 → 2.32`, `2.0 → 5.52`, `4.0 → 17.64`.
2. **Plot twist #2 — the 640 ms biological echo!** On the very first self-hearing test, `z_heard` and `z_out` were *negatively* correlated (`cos = -0.088`, `corr_z0 = -0.55`). Scanning cross-correlation lag revealed why: `VCTK.ts`'s causal `cached_conv` layers introduce a real physical round-trip group delay of **15 frames (640 ms)** (`corr_z0` jumps from `-0.55` at lag 0 to **`+0.69` at lag +15**).
3. **Efference-copy delay alignment:** Padding `decode` by 15 tail frames and slicing `z_heard[:, :, 15:15+T]` cut $\mathcal{L}_{\text{cycle}}$ in half (`1.35 → 0.68`, `cos = +0.44`) — the exact same trick human singers use to compensate for vocal-tract + cochlear latency.
4. **Stochastic vocal tract:** `VCTK.ts` runs with `add_noise=True` (breath/aspiration noise), so even aligned reafference is genuinely noisy — and `cached_conv`'s in-place ring buffer `self.pad.copy_()` blocks PyTorch backprop through the codec.

## Listen (48 kHz RAVE `VCTK.ts` Self-Hearing)

| Clip | What happened | $\mathcal{L}_{\text{cycle}}$ ↓ | $\cos_{\text{cycle}}$ ↑ | RMS | Flatness | Listen |
|---|---|---:|---:|---:|---:|---|
| **R0 — Cold RAVE** | Raw 8D vocal gesture (silence gate → warm vowel → bright glide → breath → resonance) | **0.68** | **+0.44** | 0.039 | 0.017 | <audio controls preload="metadata" src="/sonify/llm-kokoro/r0_rave_cold.wav"></audio> |
| **R1 — Reafferent** | Steered toward what the ear actually heard back (`0.45 z_out + 0.55 z_heard`) | 0.81 | +0.37 | 0.034 | 0.015 | <audio controls preload="metadata" src="/sonify/llm-kokoro/r1_rave_reafferent.wav"></audio> |

## What we learned

1. **You must calibrate sensory latency before closing a sensorimotor loop:** Without the `+15`-frame (`640 ms`) alignment, self-hearing looks anti-correlated and naive feedback destabilizes the voice.
2. **Naive mixing (`R1`) doesn't beat a predictive controller:** Simply blending `z_out` with noisy `z_heard` slightly *increased* $\mathcal{L}_{\text{cycle}}$ (`0.68 → 0.81`) because `VCTK.ts` is stochastic.
3. **The autograd wall points straight to predictive coding:** Because `VCTK.ts` is frozen, non-differentiable (`cached_conv`), and noisy, the right controller above it is [3. Sensorimotor PCN](/experiments/2026-12-29-lv-pcn-loop) — which closes a live motor↔ear feedback cycle with this node.
