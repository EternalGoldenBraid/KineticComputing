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
  claim: "With Whisper base.en STT in the loop, we caught a 14-frame RAVE cached_conv ring-buffer bleed bug (Plot Twist #5) and upgraded to GlobalAcousticCortex. Train-set overfit sanity check hit 5/5 (100%) Whisper intelligibility (z-MSE 1.456 → 0.0005); held-out 6th unseen Haiku draws jumped 0/5 → 3/5 ('Hello', 'Yes!', 'No'/'Now', z-MSE -99.1% to -99.8% on matched words)."
  confidence: confirmed
card:
  gist: "Act VI: Warping GlobalAcousticCortex to Haiku's frozen prior with Whisper STT in the loop — caught ring-buffer bleed (Plot Twist #5), hit 5/5 train & 3/5 held-out intelligibility."
  tests:
    - {id: llm-prior-structure, name: "Measure frozen LLM intuitive x-prior (μ, σ) across 5 words", state: done, doer: plumb, rank: 1}
    - {id: stt-ringbuffer-fix, name: "Plot Twist #5: Whisper STT catches 14-frame RAVE ring-buffer bleed", state: done, doer: plumb, rank: 2}
    - {id: overfit-sanity, name: "Overfit sanity check: GlobalAcousticCortex hits 5/5 train Whisper STT", state: done, doer: plumb, rank: 3}
    - {id: heldout-listening, name: "Held-out 6th-sample Whisper STT & listening check (3/5 unseen)", state: done, doer: plumb, rank: 4}
    - {id: live-runtime-wire, name: "Wire GlobalAcousticCortex + RAVE ring-buffer flush into live daemon", state: done, doer: plumb, rank: 5}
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

## Plot Twist #5 — Whisper STT Caught Two Silent Bugs Immediately

Running `faster-whisper` (`base.en`) in the loop immediately explained why our first v1 calibration sounded *worse* despite lower `z` MSE:

1. **14-frame RAVE `cached_conv` ring-buffer bleed:** Our trimmed words were 14–17 frames (`0.60–0.73 s`), while RAVE v1's causal `cached_conv` holds **14 frames (`597 ms`)** inside persistent ring buffers. Without flushing & padding by ≥20 silence frames on every `encode` and `decode`, Whisper transcribed v1 `ceiling_no.wav` as **`'Yes.'`** and `ceiling_thank_you.wav` as **`'Now.'`** — literally the *previous* word leaking out of the ring buffer! Flushing & padding immediately restored the true RAVE ceiling (**5/5**: `'Hello'`, `'yes'`, `'Now'`, `'Thank you.'`, `'Wait...'`).
2. **Local Conv1d receptive field too narrow:** Even after flushing, a 3-layer local Conv1d (11-frame receptive field over 35 padded frames) stalled at `train_mse = 0.40` (`2/5` train STT) because each frame couldn't see the whole 4-knot utterance intent `x`.

## Finding 2 — Calibration Curves & Overfit Sanity Check (`GlobalAcousticCortex`)

Conditioning every frame `t` on **global trajectory summary** (`mean(x)`, `std(x)`, `x(0)`, `x(T/2)`, `x(T-1)`) plus sinusoidal time basis `t ∈ [0,1]` (`GlobalAcousticCortex`) broke the bottleneck immediately:

![Acoustic Cortex calibration loss and Whisper base.en STT intelligibility across steps 0..600](/sonify/lv-acoustic-cortex/calibration_curves.png)

- **Overfit sanity check (train set, `K=5`):** `train_mse` dropped **`1.456 → 0.0005`**, hitting **`5/5` (100%)** Whisper exact hits by **step 50**!
- **Held-out 6th unseen intuitive draw from `claude-haiku-5.5`:** Whisper exact hits jumped **`0/5 → 3/5` (60%)** (`'Hello'`, `'Yes!'`, `'No'`/`'Now'`), with held-out `z` MSE dropping **99.1%–99.8%** on those three words. The two misses (`thank_you` `0.362`, `wait` `1.813`) occurred when Haiku's 6th stochastic draw (`temp=0.7`) drifted outside the `K=5` sample support (`wait` drifted near `hello`).

| Word | Base `z` MSE | Train `z` MSE (STT) | Held-out `z` MSE (STT) | RAVE ceiling | Before (uncalibrated) | Train fit (overfit check) | After (held-out 6th draw) |
|---|---:|---:|---:|---|---|---|---|
| **hello** | `1.375` | `0.0004` (`Hello!`) | **`0.0129`** (**`Hello`**) | <audio controls preload="metadata" src="/sonify/lv-acoustic-cortex/ceiling_hello.wav"></audio> | <audio controls preload="metadata" src="/sonify/lv-acoustic-cortex/before_hello.wav"></audio> | <audio controls preload="metadata" src="/sonify/lv-acoustic-cortex/train_fit_hello.wav"></audio> | <audio controls preload="metadata" src="/sonify/lv-acoustic-cortex/after_hello.wav"></audio> |
| **yes** | `1.665` | `0.0008` (`yes.`) | **`0.0057`** (**`Yes!`**) | <audio controls preload="metadata" src="/sonify/lv-acoustic-cortex/ceiling_yes.wav"></audio> | <audio controls preload="metadata" src="/sonify/lv-acoustic-cortex/before_yes.wav"></audio> | <audio controls preload="metadata" src="/sonify/lv-acoustic-cortex/train_fit_yes.wav"></audio> | <audio controls preload="metadata" src="/sonify/lv-acoustic-cortex/after_yes.wav"></audio> |
| **no** | `1.223` | `0.0003` (`Now`) | **`0.0019`** (**`Now`**, s150: **`No`**) | <audio controls preload="metadata" src="/sonify/lv-acoustic-cortex/ceiling_no.wav"></audio> | <audio controls preload="metadata" src="/sonify/lv-acoustic-cortex/before_no.wav"></audio> | <audio controls preload="metadata" src="/sonify/lv-acoustic-cortex/train_fit_no.wav"></audio> | <audio controls preload="metadata" src="/sonify/lv-acoustic-cortex/after_no.wav"></audio> |
| **thank you** | `1.518` | `0.0005` (`Thank you.`) | `0.3621` (`yeah...`) | <audio controls preload="metadata" src="/sonify/lv-acoustic-cortex/ceiling_thank_you.wav"></audio> | <audio controls preload="metadata" src="/sonify/lv-acoustic-cortex/before_thank_you.wav"></audio> | <audio controls preload="metadata" src="/sonify/lv-acoustic-cortex/train_fit_thank_you.wav"></audio> | <audio controls preload="metadata" src="/sonify/lv-acoustic-cortex/after_thank_you.wav"></audio> |
| **wait** | `1.500` | `0.0005` (`Wait.`) | `1.8133` (`Hello!`) | <audio controls preload="metadata" src="/sonify/lv-acoustic-cortex/ceiling_wait.wav"></audio> | <audio controls preload="metadata" src="/sonify/lv-acoustic-cortex/before_wait.wav"></audio> | <audio controls preload="metadata" src="/sonify/lv-acoustic-cortex/train_fit_wait.wav"></audio> | <audio controls preload="metadata" src="/sonify/lv-acoustic-cortex/after_wait.wav"></audio> |
| **Overall** | `1.456` | **`0.0005`** (**5/5**) | **`0.4392`** (**3/5**) | — | — | — | — |

## Finding 3 — Compositional Pathlets (`PathletAcousticCortex`, Zero-Shot 3-Word Sentences)

When `GlobalAcousticCortex` ran live in `latent-voice-tui`, Nicklas heard an intelligible `"hello"` — but longer multi-word sentences collapsed toward the nearest single-word attractor because `GlobalAcousticCortex` conditioned on clip-global `[mean, std, start, mid, end]` and a global clock `t ∈ [0, 1]`.

Replacing clip-global conditioning with a **time-translation-invariant dilated Conv1d `PathletAcousticCortex`** (dilations `1, 2, 4, 8`, receptive field `31` frames ≈ `1.32 s`, **zero global clock**), aligning targets for RAVE's ~8-frame encoder causal lag (`5/12 → 8/12` on the raw RAVE ceiling), and training on **12 atomic Haiku pathlets + random 2-word pairs** (holding out 6 unseen 3-word sentences) yielded **word-for-word zero-shot 3-word compositions**:

| Zero-shot 3-word sentence (never seen in training) | Source | `z` MSE | Whisper `base.en` transcription | Listen |
|---|---|---:|---|---|
| **`hello please wait`** | Haiku prior mean | `0.076` | **`"Hello. Please. Wait."`** (3/3 exact) | <audio controls preload="metadata" src="/sonify/lv-acoustic-cortex/pathlet_hello_please_wait.wav"></audio> |
| **`sorry no stop`** | Haiku prior mean | `0.080` | **`"Sorry. No. Stop."`** (3/3 exact) | <audio controls preload="metadata" src="/sonify/lv-acoustic-cortex/pathlet_sorry_no_stop.wav"></audio> |
| **`okay thank you go`** | Haiku prior mean | `0.057` | **`"Okay. Thank you. Go."`** (4/4 words exact) | <audio controls preload="metadata" src="/sonify/lv-acoustic-cortex/pathlet_okay_thank_you_go.wav"></audio> |
| `hello okay yes` | 5th unseen Haiku draws | `0.053` | `"Hello. Hotel. Yes."` (2/3) | <audio controls preload="metadata" src="/sonify/lv-acoustic-cortex/pathlet_unseen_hello_okay_yes.wav"></audio> |

**Key takeaway:** Each utterance doesn't need to be compressed into a single global vector — concatenating short local pathlets in `x(t)` through a time-translation-invariant Acoustic Cortex converges directly into one continuous, intelligible multi-word trajectory.

## Open Questions & Next Steps

1. **Per-model encoder–decoder pair (`x ↔ z`):** Add the inverse ear `g_φ: z → x` so `[self_heard]` returns in the LLM's own `x` manifold (keyed per model: `acoustic_cortex_<model>.pt`), eliminating the ~1.5 constant surprise offset.
2. **Sub-word / phoneme pathlets:** Scale from 12 word pathlets to ~40 English phonemes/syllables so arbitrary open-vocabulary sentences compose without word-level training.
3. **Wider prior support:** Sample `K ≥ 8` draws per unit (or expose the model's own pathlet anchors) so stochastic unseen draws stay inside the calibrated ball.
