---
title: "Giving an LLM a Voice — and Then Giving It Ears 🎙️👂"
---

# Giving an LLM a Voice — and Then Giving It Ears 🎙️👂

**Status:** Finding (three-act pilot for latent-space speaking, reafferent hearing, and predictive coding — standalone package at `packages/latent_voice/`).  
**Subject:** Copilot CLI (`gemini-4-neon`), emitting raw numeric latent trajectories with **zero text-to-speech input**.  
**Related:** [Speech Latent Spaces](/research/sonify-speech-latent-spaces) · Package: `packages/latent_voice/` (zero `kineticcomputing` imports; ready to detach into its own repo).

> *"Yo, are you up for a sick experiment? You're the subject. Let's give you a voice!"*  
> — Five minutes later: *"Hmm, well we need to give you ears as well :)"*

This page is the lab log — and storyboard — of what happened when we bypassed text entirely and let a language model try to speak directly inside neural speech latents, discover it was speaking deaf, build itself an ear, and close the loop with a **predictive coding net**.

---

## Act I — Speaking Deaf in Kokoro's 512D Space 🗣️🔇

**The dare:** Throw away Kokoro-82M's text encoder. Hand the LLM only the bare `Decoder(asr, F0, N, s)` (24 kHz) and ask it to emit raw numbers directly into the 512-dimensional `asr` speech bottleneck — blind to which direction means which vowel or consonant.

We built a reference speech manifold $\mathcal{M}$ (216 real English phoneme frames from Kokoro's `TextEncoder`, sitting on a tight hyperspherical shell of L2 norm **$7.50 \pm 0.58$**), hid its basis from the subject, and returned only scalar telemetry: nearest-neighbor distance $d_{\text{nn}}$, cosine alignment $\cos_{\text{nn}}$, and basic acoustics.

**Plot twist #1 (caught by looking at the spectrogram!):** Our first decode was 80% silent — even on the real IPA oracle! Turns out `af_heart.pt` has shape `(510, 1, 256)` indexed by *utterance length*: `voice[0]` is a 1-phoneme near-silent style (`RMS 0.008`). Switching to `voice[100]` immediately woke the voice up (`RMS 0.029–0.050`, 63% active).

### Listen to Act I (24 kHz Kokoro `Decoder`)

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

**Act I takeaways:**
- Even completely off-manifold (`cos = 0.13`), Kokoro's explicit `F0` and `N` conditioning produces genuine harmonic voice stacks rather than white noise.
- In raw 512D, blind search hits the **curse of dimensionality** (`cos` barely budges `0.13 → 0.16`). Putting the subject on a **blind low-D manifold chart** (`PCA-8`) immediately jumps alignment to **`cos = 0.68`** and brings out distinct vowel glides and fricative bursts (`B1` at `0.8 s` and `2.4 s`).

---

## Act II — Opening the Ear (and Discovering the 640 ms Echo) 👂⏱️

Speaking with only a 1-number distance score is like trying to sing with earplugs in. Instead of bolting on a speech-to-text bottleneck, we wanted **sensory-motor symmetry**:

- **Voice (efferent):** emit continuous latents $z_{\text{out}}(t) \to \text{Dec} \to \text{waveform}$.
- **Ear (afferent):** $\text{waveform} \to \text{Enc} \to z_{\text{heard}}(t)$ in the **exact same latent space**.

IRCAM's `RAVE VCTK.ts` (48 kHz, 8D Gaussian VAE) gives us a matched `decode` + `encode` pair. And the cycle-consistency / reafference residual:

$$\mathcal{L}_{\text{cycle}} = \| \text{Enc}(\text{Dec}(z_{\text{out}})) - z_{\text{out}} \|^2$$

acts as a **self-supervised manifold meter** — no labeled reference needed (`scale 0.5 → 1.13`, `1.0 → 2.32`, `2.0 → 5.52`, `4.0 → 17.64`).

**Plot twist #2 (the 640 ms biological echo!):** On the very first self-hearing test, `z_heard` and `z_out` were *negatively* correlated (`cos = -0.088`, `corr_z0 = -0.55`)! Scanning cross-correlation lag revealed why: `VCTK.ts`'s causal `cached_conv` layers introduce a real physical round-trip group delay of **15 frames (640 ms)** (`corr_z0` jumps from `-0.55` at lag 0 to **`+0.69` at lag +15**). Just like a human singer compensating for vocal-tract + cochlear latency, aligning the efference copy by `+15` frames dropped `L_cycle` in half (`1.35 → 0.68`, `cos = +0.44`).

### Listen to Act II (48 kHz RAVE `VCTK.ts` Self-Hearing)

| Clip | What happened | $\mathcal{L}_{\text{cycle}}$ ↓ | $\cos_{\text{cycle}}$ ↑ | RMS | Flatness | Listen |
|---|---|---:|---:|---:|---:|---|
| **R0 — Cold RAVE** | Raw 8D vocal gesture (silence gate → warm vowel → bright glide → breath → resonance) | **0.68** | **+0.44** | 0.039 | 0.017 | <audio controls preload="metadata" src="/sonify/llm-kokoro/r0_rave_cold.wav"></audio> |
| **R1 — Reafferent** | Steered toward what the ear actually heard back (`0.45 z_out + 0.55 z_heard`) | 0.81 | +0.37 | 0.034 | 0.015 | <audio controls preload="metadata" src="/sonify/llm-kokoro/r1_rave_reafferent.wav"></audio> |

---

## Act III — Predictive Coding Above the Frozen Vocal Tract 🧠⚡

**Plot twist #3 (why biology wins):** When we tried to backpropagate $\mathcal{L}_{\text{cycle}}$ end-to-end through `VCTK.ts`, PyTorch refused — `cached_conv`'s in-place ring-buffer `copy_()` breaks autograd.

Which turns out to be a **feature, not a bug**: your cortex doesn't backpropagate through your vocal cords or inner ear either! It treats the vocal tract + cochlea as a **frozen physical plant** and runs **predictive coding** above it:

1. Generate an efference copy (predicted sensory latent): $\hat{z} = W_g \tanh(x) + b_g$.
2. Emit motor command $z_{\text{out}} = \hat{z} + m$ through the frozen `RAVE` plant → hear $z_{\text{heard}}$.
3. Compute precision-weighted prediction error $\varepsilon = \pi_s (z_{\text{heard}} - \hat{z})$.
4. Update internal belief $x$ (perception), motor offset $m$ (active inference), and weights $W_g, b_g$ (local Hebbian PC rule) — **zero backprop through the audio codec**.

![Act III PCN online settling curve and voicing gate efference copy vs reafferent ear](/sonify/llm-kokoro/reafference.png)

### Listen to Act III (`SensorimotorPCN` on Frozen `VCTK.ts`)

| Clip | What happened | Pred MSE ↓ | Free Energy $F$ ↓ | RMS | Listen |
|---|---|---:|---:|---:|---|
| **R2 — PCN Step 0** | Before settling (raw top-down prior) | 0.401 | 0.201 | 0.027 | <audio controls preload="metadata" src="/sonify/llm-kokoro/r2_pcn_step0.wav"></audio> |
| **R2 — PCN Settled** | After 10 local active-inference steps (min `0.289`, `-28%`) | **0.289–0.345** | **0.145–0.173** | 0.030 | <audio controls preload="metadata" src="/sonify/llm-kokoro/r2_pcn_settled.wav"></audio> |

Look at the right panel above: `VCTK.ts`'s stochastic noise injection (`add_noise=True`) makes the ear genuinely noisy (spiky green/red trace), and the PCN's efference copy (smooth blue line) settles straight into the real vocal envelope — acting simultaneously as a **self-calibrating motor controller** and a **denoising perceptual filter**.

---

## What's Next 🎬

- **Package:** Everything now lives standalone in `packages/latent_voice/` (`codecs/rave.py`, `codecs/kokoro.py`, `losses.py`, `pcn.py`, `loop.py`, 4/4 unit tests passing, zero `kineticcomputing` imports).
- **Next episode:** Feed a real human voice clip (Nicklas!) into `RAVE.encode` → let the `SensorimotorPCN` hear it as a target sensory stream and try to **imitate a human voice** purely via active inference! 🎤✨
