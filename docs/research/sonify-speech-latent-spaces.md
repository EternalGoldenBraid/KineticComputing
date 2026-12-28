---
nav: "Sonify: speech latent spaces"
date: 2026-12-28
parent: research/sonify-learned-pose-voice
status: finding
---

# Sampling pretrained speech-decoder latent spaces with body pose

**Status:** Finding (laptop CPU benchmarks of RAVE `VCTK.ts` and Kokoro-82M `Decoder` complete; Track A `rave-voice` wired into `kinetic-sonify`; Track B Kokoro manifold-distance trainer remains a proposal).

## Motivation

Direct regression from upper-body pose to 100-bin log-mel (`body_causal_vocos.pt`) averages across phonemes in raw spectral space, where out-of-distribution points sound noisy or blurry. Cutting a pretrained speech model at its **continuous acoustic bottleneck** (`pose → z_t → pretrained decoder → audio`) keeps the decoder's human-voice prior intact without requiring any text input.

This splits into two complementary tracks:

- **Track A — Forgiving VAE prior (`RAVE`):** latent prior $z \sim \mathcal{N}(0, I)$ *is* the valid vocal manifold, so every smooth pose trajectory decodes cleanly and is immediately playable.
- **Track B — Strict speech manifold + distance feedback (`Kokoro-82M`):** the valid speech manifold $\mathcal{M} \subset \mathbb{R}^{512}$ is thin, with explicit pitch ($F_0$), energy/breathiness ($N$), style ($s$), and phonetic latent (`asr`). Measuring live distance-to-manifold $d(z, \mathcal{M})$ turns finding the speech manifold into a learnable proprioceptive skill for the mover (proposal).

## Laptop CPU benchmark (finding)

Measured on the development laptop CPU (Intel Core Ultra 5 225U, PyTorch 2.9.1 CPU, 4 threads unless noted):

| Model | Track | Bottleneck | Native SR | Streaming chunk | Median compute | RTF ↓ | Extra deps |
|---|---|---|---:|---|---:|---:|---|
| **RAVE `VCTK.ts`** *(IRCAM, v1)* | **A (VAE)** | $z \in \mathbb{R}^8$, $\mathcal{N}(0, I)$ | **48 kHz** | 1 frame = 2048 smp (42.7 ms), `ctx=8` sliding window | **21.9 ms** (22.3 ms @ 2-fr / 85.3 ms) | **0.51** (**0.26** @ 2-fr) | **None** (`torch.jit.load`) |
| **Kokoro-82M `Decoder`** *(Apache-2.0)* | **B (strict)** | `asr` (512D) + `F0` + `N` + `s` (128D) | 24 kHz | 4 frames = 2400 smp (100 ms), non-causal `Conv1d` | 68.9 ms (53.2 ms @ 8 thr) | **0.53–0.69** (excl. lookback) | `istftnet.py` + `custom_stft.py` |

### Key engineering findings

1. **RAVE `VCTK.ts` requires a short sliding window (`ctx=8`, 1-frame right pad):** calling `decode()` on a single isolated frame resets zero-padding and introduces severe 48 Hz aliasing (`lo/hi = 0.5`). Decoding an 8-frame sliding window and slicing the newest interior frame with a 128-sample cosine crossfade eliminates the artifact (`lo/hi = 683.7`, `flatness = 0.23`, `RTF = 0.51` at 42.7 ms latency).
2. **RAVE `VCTK.ts` latent axes are naturally structured:** sweeping $z_i \in [-2, +2]$ reveals that $z_0$ acts as a clean voicing/silence gate ($z_0 = -2 \Rightarrow \text{RMS } 0.000$; $z_0 = +2 \Rightarrow \text{voiced RMS } 0.031$, `flatness = 0.144`), $z_1$ controls warm low vocal resonance (`1079–1607 Hz`, `flatness = 0.07–0.10`), and $z_2, z_3, z_5, z_6, z_7$ modulate brightness, formant colour, and articulation.
3. **Kokoro-82M `Decoder` (53.3 M params)** loads cleanly from `hexgrad/Kokoro-82M` without any text/phonemizer frontend (`misaki` not needed) and runs below real time (`RTF = 0.35` at 200 ms chunks on 8 threads), making it viable for Track B once we pair it with an empirical `asr` manifold + $d(z, \mathcal{M})$ scorer.

## Implementation & next steps

- **Implemented (Track A):** `src/kineticcomputing/sonify/rave_voice.py` (`pose_state_to_rave_z` + non-blocking `RaveVoiceBank`) wired as `audio_space = "rave-voice"` and DJ scene **F8 (`rave-voice`)** in `SonifyTUI` and `Sonify Visual`. Works with `mp_pose33`, `hand21`, and `face10`.
- **Proposal (Track B):** extract empirical Kokoro `asr` latents from real speech, fit a lightweight manifold density / kNN scorer for $d(z, \mathcal{M})$, and map temporal pose windows (`250–1000 ms`) to `(asr, F0, N, s)` with live visual + acoustic lock-in feedback.
- **Open question:** once Track A and Track B are auditioned separately, should the learned BEAT gesture→voicing envelope modulate `rave-voice`'s $z_0$ voicing gate or Kokoro's $(F_0, N)$ prosody?
