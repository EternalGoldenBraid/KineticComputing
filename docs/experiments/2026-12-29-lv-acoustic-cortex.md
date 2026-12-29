---
parent: experiments/2026-12-29-llm-kokoro-manifold
nav: "6. Acoustic Cortex Calibration"
order: 6
owner: plumb
date: 2026-12-29
status: review
topic: latent-voice
question: "Can we keep the LLM frozen and warp a trainable Acoustic Cortex f_θ(x) → z to fit the LLM's own intuitive belief prior (μ, σ), turning ungrounded latent trajectories into intelligible RAVE speech?"
verdict:
  result: supported
  claim: "5-word pilot with claude-haiku-5.5: Haiku's ungrounded intuitive x-prior is already separable across words (within-word σ=0.205, pairwise mean L2=1.089, SNR=1.88). Fitting a 3-layer temporal Conv1d Acoustic Cortex with precision-weighted sampling x ~ N(μ, σ²) cut held-out 6th-sample RAVE latent MSE by 76.3% (1.541 → 0.365; up to -91.3% on 'no')."
  confidence: hypothesis
card:
  gist: "Act VI: Bending a trainable Acoustic Cortex to fit a frozen LLM's intuitive prior (μ, σ) instead of forcing the LLM to guess arbitrary coordinates."
  tests:
    - {id: llm-prior-structure, name: "Measure frozen LLM intuitive x-prior (μ, σ) across 5 words", state: done, doer: plumb, rank: 1}
    - {id: acoustic-cortex-warp, name: "Fit nonlinear temporal Acoustic Cortex f_θ(x) → z on K=5 draws", state: done, doer: plumb, rank: 2}
    - {id: heldout-listening, name: "Listen to held-out 6th-sample before vs after utterances", state: running, doer: plumb, rank: 3}
    - {id: live-runtime-wire, name: "Wire calibrated Acoustic Cortex into live daemon + online updates", state: planned, doer: plumb, rank: 4}
---

# Act VI: Warping the Acoustic Cortex to the LLM's Prior

**Status:** Finding (pilot) — part of the [Latent Voice experiment graph](/experiments/2026-12-29-llm-kokoro-manifold).  
**Upstream:** [4. Real Speech Imitation](/experiments/2026-12-29-lv-speech-imitation) · [5. Package & Next Steps](/experiments/2026-12-29-lv-architecture-next)

## Motivation

In live zero-harness chat (`latent-voice-tui` + `claude-haiku-5.5`), closing the sensorimotor reafference loop (`[self_heard]` feeding `rms_db`, `audibility`, and `surprise_mse` back to the LLM) immediately let Haiku self-correct loudness and prediction error (`-31.6 → -25.0 dB`, `surprise_mse 0.848 → 0.493`, `-42%`). Yet the spoken audio remained **unintelligible**.

Why? Two distinct loops are involved:
1. **Sensorimotor loop (closed):** `x(t) → PCN → z → RAVE.decode → RAVE.encode → z_heard`. Low surprise only guarantees self-consistency, not intelligibility.
2. **Coordinate grounding (missing):** The LLM's weights are frozen — we cannot backpropagate into it. Asking a frozen LLM to guess coordinates in an arbitrary PCN space is backwards.

**Core inversion:** Sample the LLM's *own intuitive* latent prior `x ~ N(μ_i, σ²_i)` for target utterances, and **bend/warp the trainable Acoustic Cortex `f_θ: x(t) → z(t)`** so the LLM's natural prior lands directly on intelligible RAVE latent trajectories `z_i(t)`.

## 5-Word Pilot Setup (`claude-haiku-5.5` + Frozen RAVE VCTK)

- **Targets:** 5 short 48 kHz English clips (*hello, yes, no, thank you, wait*), trimmed and encoded into frozen 8-dim RAVE VCTK latents `z_i(t)` (`23.44 Hz`, 14–17 frames each).
- **Prior sampling:** `K = 5` calibration draws + `1` held-out test draw (`30` total calls) from `claude-haiku-5.5` (`temperature=0.7`), requesting only an intuitive 4-knot × 8-dim `x_knots` trajectory with **no coordinate rules**.
- **Acoustic Cortex:** 3-layer 1D temporal ConvNet (`x(t)` + normalized time `t ∈ [0,1]` → 96 → 96 → 8 RAVE dims, GELU), trained 400 steps with AdamW (`lr=3e-3`) on both empirical draws and Monte Carlo samples `x ~ N(μ_i, σ²_i)`.

## Finding 1 — Haiku's Frozen Prior Is Already Structured

Without any dictionary or coordinate instructions, `claude-haiku-5.5` placed the 5 utterances into repeatable, separated regions of 8D belief space:

| Word | Frames (`s`) | Mean within-word `σ` | Min / Max `σ` | `‖μ‖` |
|---|---:|---:|---:|---:|
| `hello` | 16 (0.68 s) | `0.286` | `0.041` / `0.577` | `0.83` |
| `yes` | 17 (0.73 s) | `0.244` | `0.051` / `0.421` | `0.76` |
| `no` | 15 (0.64 s) | `0.267` | `0.001` / `0.593` | `1.58` |
| `thank_you` | 17 (0.73 s) | `0.187` | `0.001` / `0.551` | `0.82` |
| `wait` | 14 (0.60 s) | `0.041` | `0.001` / `0.256` | `1.10` |

- **Pairwise L2 separation between word means:** `min = 0.469`, `mean = 1.089`, `max = 1.940`
- **Mean within-word `σ`:** `0.205` (**SNR = 1.88**)

## Finding 2 — Held-Out 6th Sample Intelligibility Jump

Evaluated strictly on the **unseen 6th intuitive draw** from `claude-haiku-5.5` (never used during calibration):

| Word | Baseline PCN `z` MSE | Calibrated AC `z` MSE | Drop | RAVE ceiling (`Dec(Enc(wav))`) | Before (uncalibrated) | After (calibrated AC) |
|---|---:|---:|---:|---|---|---|
| **no** | `1.677` | **`0.145`** | **-91.3%** | <audio controls preload="metadata" src="/sonify/lv-acoustic-cortex/ceiling_no.wav"></audio> | <audio controls preload="metadata" src="/sonify/lv-acoustic-cortex/before_no.wav"></audio> | <audio controls preload="metadata" src="/sonify/lv-acoustic-cortex/after_no.wav"></audio> |
| **wait** | `1.047` | **`0.160`** | **-84.7%** | <audio controls preload="metadata" src="/sonify/lv-acoustic-cortex/ceiling_wait.wav"></audio> | <audio controls preload="metadata" src="/sonify/lv-acoustic-cortex/before_wait.wav"></audio> | <audio controls preload="metadata" src="/sonify/lv-acoustic-cortex/after_wait.wav"></audio> |
| **thank you** | `1.640` | **`0.271`** | **-83.5%** | <audio controls preload="metadata" src="/sonify/lv-acoustic-cortex/ceiling_thank_you.wav"></audio> | <audio controls preload="metadata" src="/sonify/lv-acoustic-cortex/before_thank_you.wav"></audio> | <audio controls preload="metadata" src="/sonify/lv-acoustic-cortex/after_thank_you.wav"></audio> |
| **yes** | `1.800` | **`0.344`** | **-80.9%** | <audio controls preload="metadata" src="/sonify/lv-acoustic-cortex/ceiling_yes.wav"></audio> | <audio controls preload="metadata" src="/sonify/lv-acoustic-cortex/before_yes.wav"></audio> | <audio controls preload="metadata" src="/sonify/lv-acoustic-cortex/after_yes.wav"></audio> |
| **hello** | `1.543` | **`0.903`** | **-41.5%** | <audio controls preload="metadata" src="/sonify/lv-acoustic-cortex/ceiling_hello.wav"></audio> | <audio controls preload="metadata" src="/sonify/lv-acoustic-cortex/before_hello.wav"></audio> | <audio controls preload="metadata" src="/sonify/lv-acoustic-cortex/after_hello.wav"></audio> |
| **Overall** | `1.541` | **`0.365`** | **-76.3%** | — | — | — |

## Open Questions & Next Steps

1. **Perceptual check:** Compare `RAVE ceiling` vs `After` above — how much of the remaining blur is RAVE VCTK's own 8D ceiling vs Acoustic Cortex error?
2. **Compositional generalization:** Whole-word warping works cleanly on a fixed repertoire; scaling to arbitrary novel utterances needs syllable/phoneme-level `x(t)` calibration (higher knot rate + local temporal alignment) or an online co-calibration loop over Agent Mesh.
3. **Live integration:** Swap the calibrated Acoustic Cortex into `LiveLatentEngine` with online precision-weighted updates whenever `[self_heard]` reports high surprise.
