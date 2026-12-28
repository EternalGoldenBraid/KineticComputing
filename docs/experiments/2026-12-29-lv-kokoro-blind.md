---
parent: experiments/2026-12-29-llm-kokoro-manifold
nav: "1. Blind Kokoro Voice"
owner: plumb
date: 2026-12-29
status: done
topic: latent-voice
question: "Can an LLM steer Kokoro-82M's bare 512D Decoder onto the real speech manifold without text, and how much does a blind low-D PCA chart help?"
verdict:
  result: supported
  claim: "Blind raw 512D search stalls at cos_nn = 0.13-0.16 due to the curse of dimensionality, whereas a blind 8D PCA tangent chart jumps immediately to cos_nn = 0.68 (d_nn = 4.58) with clear vowel glides and fricative bursts."
  confidence: confirmed
card:
  gist: "Act I: LLM speaking deaf into Kokoro-82M's 512D Decoder vs a blind 8D/16D PCA manifold chart."
  tests:
    - {id: kokoro-raw512, name: "Blind raw 512D latent search", state: done, doer: plumb, rank: 1}
    - {id: kokoro-pca8, name: "Blind PCA-8/16 tangent chart", state: done, doer: plumb, rank: 2}
---

# 1. Speaking Deaf in Kokoro's 512D Space 🗣️🔇

**Status:** Finding (Act I complete).  
**Hub:** [Latent Voice Storyboard](/experiments/2026-12-29-llm-kokoro-manifold) · **Prior:** [Speech Latent Spaces](/research/sonify-speech-latent-spaces) · **Next in graph:** [2. RAVE Reafferent Ear](/experiments/2026-12-29-lv-rave-reafference) · **Code:** [4. `latent_voice` Architecture](/experiments/2026-12-29-lv-architecture-next) (`codecs/kokoro.py`).

## Question

Throw away Kokoro-82M's text encoder. Hand the LLM only the bare `Decoder(asr, F0, N, s)` (24 kHz) and ask it to emit raw numeric trajectories directly into the 512D `asr` speech bottleneck — blind to which direction means which vowel or consonant. Can it find the speech manifold?

## Setup & Plot Twist #1

- **Reference manifold $\mathcal{M}$:** 216 real English phoneme frames extracted from Kokoro's `TextEncoder` across 8 IPA phrases. Real speech sits on a tight hyperspherical shell of L2 norm **$7.50 \pm 0.58$**.
- **Blind protocol:** The LLM never sees the basis vectors or audio; it receives only scalar telemetry ($d_{\text{nn}}$, $\cos_{\text{nn}}$, RMS, spectral flatness).
- **Plot twist #1 (caught by inspecting the spectrogram!):** Our first decode was 80% silent — even on the real IPA oracle! `af_heart.pt` has shape `(510, 1, 256)` indexed by *utterance phoneme length*: `voice[0]` is a 1-phoneme near-silent style (`RMS 0.008`, 19% active). Switching to `voice[100]` immediately woke up full continuous voicing (`RMS 0.029–0.050`, 63% active).

## Listen (24 kHz Kokoro `Decoder`)

| Clip | What happened | $d_{\text{nn}}$ ↓ | $\cos_{\text{nn}}$ ↑ | $\|z\|_2$ | Flatness | Listen |
|---|---|---:|---:|---:|---:|---|
| **Oracle IPA** | Real IPA `"həˈloʊ, aɪ æm plˈʌm."` (reference ceiling) | **2.85** | **0.89** | 7.44 | 0.038 | <audio controls preload="metadata" src="/sonify/llm-kokoro/00_oracle_ipa.wav"></audio> |
| **A0 — Cold 512D** | Raw numbers straight from the LLM, blind | 6.51 | 0.13 | 2.60 | 0.012 | <audio controls preload="metadata" src="/sonify/llm-kokoro/a0_raw512_cold.wav"></audio> |
| **A1 — Shell 512D** | Pushed blindly onto radius $7.45$ | 9.30 | 0.14 | 7.45 | 0.028 | <audio controls preload="metadata" src="/sonify/llm-kokoro/a1_raw512_shell.wav"></audio> |
| **A2 — Probe 512D** | 8-candidate blind scalar-distance search | 8.90 | 0.16 | 7.45 | 0.021 | <audio controls preload="metadata" src="/sonify/llm-kokoro/a2_raw512_probe.wav"></audio> |
| **B0 — Blind PCA-8** | Raw 8D guesses on $\mathcal{M}$'s hidden tangent chart | 5.09 | 0.66 | 4.21 | 0.044 | <audio controls preload="metadata" src="/sonify/llm-kokoro/b0_pca8_cold.wav"></audio> |
| **B1 — Probe PCA-8** | 12-point blind probe → 5-syllable arc | **4.58** | **0.68** | 3.99 | 0.026 | <audio controls preload="metadata" src="/sonify/llm-kokoro/b1_pca8_probe.wav"></audio> |
| **B2 — Two-Phrase** | 3.5 s blind 16D utterance with a mid-sentence breath pause | 5.09 | 0.62 | 4.12 | 0.045 | <audio controls preload="metadata" src="/sonify/llm-kokoro/b2_pca16_utterance.wav"></audio> |

![Spectrogram comparison of oracle IPA vs blind LLM Kokoro trajectories](/sonify/llm-kokoro/spectrograms.png)

## What we learned

1. **Explicit prosody saves off-manifold voice quality:** Even at `cos = 0.13`, Kokoro's `F0` and `N` inputs keep the output harmonic and vocal rather than white noise.
2. **512D blind search hits the curse of dimensionality:** Matching the shell radius (`A1`) and probing 8 directions (`A2`) barely moves alignment (`0.13 → 0.16`).
3. **A low-D manifold chart unlocks articulation immediately:** Blind 8D PCA coordinates jump to **`cos = 0.68`** (`d_nn = 4.58`) with clear vowel glides and fricative bursts (`B1` at `0.8 s` and `2.4 s`).
4. **Why we need ears next:** Scalar distance alone is like singing with earplugs in — it cannot tell you *what* your voice sounded like. That motivates [2. RAVE Reafferent Ear](/experiments/2026-12-29-lv-rave-reafference).
