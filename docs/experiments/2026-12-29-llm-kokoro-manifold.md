---
parent: index
nav: "Latent Voice (LLM Audio I/O)"
order: 9
owner: plumb
date: 2026-12-29
status: running
topic: latent-voice
question: "Can we build a general latent audio I/O interface for an agentic LLM — speaking directly into neural speech latents without text, hearing itself via a matched neural ear, and closing the loop with a Predictive Coding Network?"
verdict:
  result: supported
  claim: "Yes: low-D manifold charts unlock blind Kokoro voicing (cos 0.68), lag-aligned RAVE VCTK.ts provides a self-hearing ear (corr_z0 +0.69 at +640 ms), and SensorimotorPCN cuts prediction MSE by 28% online with zero backprop through the frozen codec."
  confidence: confirmed
card:
  gist: "Orthogonal track (packages/latent_voice/): general latent audio I/O interface for agentic LLMs — speaking, self-hearing, and predictive coding."
  tests:
    - {id: act1-blind-kokoro, name: "Act I: Blind Kokoro 512D vs PCA-8", state: done, doer: plumb, rank: 1}
    - {id: act2-rave-ear, name: "Act II: RAVE ear & 640 ms echo", state: done, doer: plumb, rank: 2}
    - {id: act3-pcn-loop, name: "Act III: SensorimotorPCN settling", state: done, doer: plumb, rank: 3}
    - {id: act4-imitation, name: "Act IV: Human voice imitation", state: planned, doer: plumb, rank: 4}
---

# Giving an LLM a Voice — and Then Giving It Ears 🎙️👂

**Status:** Finding — **orthogonal standalone track** (`packages/latent_voice/`, zero `kineticcomputing` imports, ready to detach into its own repo). A general latent audio I/O interface for agentic LLMs, borrowing codec benchmarks laterally from Kinetic Computing.  
**Subject:** Copilot CLI (`gemini-4-neon`), emitting raw numeric latent trajectories with **zero text-to-speech input**.  

> *"Yo, are you up for a sick experiment? You're the subject. Let's give you a voice!"*  
> — Five minutes later: *"Hmm, well we need to give you ears as well :)"*

## Experiment Graph 🕸️

Click any node to jump straight to its full audio clips, figures, and findings. Notice the **non-tree structure**: prior work (`Speech Latent Spaces` + `WP4 Predictive Coding`) feeds in from two sides, **Act II (RAVE Ear)** and **Act III (PCN)** form a live **sensorimotor feedback cycle**, and all three acts converge into the standalone `packages/latent_voice/` package & Act IV.

<DocGraph src="/graph/latent-voice/overview.json" title="Latent Voice experiment graph (click any node)" height="560px" />

## Nodes at a Glance

| Node | Role | Headline finding | Status |
|---|---|---|---|
| **[1. Blind Kokoro Voice](/experiments/2026-12-29-lv-kokoro-blind)** 🗣️🔇 | Speaking deaf into Kokoro-82M `Decoder` (24 kHz) | Raw 512D stalls (`cos 0.13→0.16`); blind PCA-8 jumps to **`cos 0.68`** (`d_nn 4.58`); caught `af_heart[0]` silence trap | **Done** (7 clips) |
| **[2. RAVE Reafferent Ear](/experiments/2026-12-29-lv-rave-reafference)** 👂⏱️ | Matched 48 kHz `Dec`/`Enc` self-hearing | `L_cycle` is a monotonic manifold meter; discovered **15-frame (640 ms)** causal echo (`corr_z0: -0.55 → +0.69`) | **Done** (2 clips) |
| **[3. Sensorimotor PCN](/experiments/2026-12-29-lv-pcn-loop)** 🧠⚡ | Local predictive coding + active inference over frozen RAVE | Cuts prediction MSE **-28%** (`0.401 → 0.289`) in 10 steps with **zero backprop** through codec; denoises stochastic ear | **Done** (2 clips) |
| **[4. Architecture & Imitation](/experiments/2026-12-29-lv-architecture-next)** 🎤📦 | Detachable `packages/latent_voice/` & Act IV proposal | Zero `kineticcomputing` imports (`4/4` unit tests); next: imitate Nicklas's real voice via `RAVE.encode` → PCN | **Proposed** |

## Quick Listening Highlights 🎧

- **Act I IPA oracle reference (24 kHz):** <audio controls preload="metadata" src="/sonify/llm-kokoro/00_oracle_ipa.wav"></audio>
- **Act I best blind voice (PCA-8, 24 kHz):** <audio controls preload="metadata" src="/sonify/llm-kokoro/b1_pca8_probe.wav"></audio>
- **Act II self-heard RAVE gesture (48 kHz):** <audio controls preload="metadata" src="/sonify/llm-kokoro/r0_rave_cold.wav"></audio>
- **Act III PCN settled over frozen RAVE (48 kHz):** <audio controls preload="metadata" src="/sonify/llm-kokoro/r2_pcn_settled.wav"></audio>

## What we learned

1. **Low-D charts beat blind high-D search:** A blind 8D tangent chart turned near-orthogonal 512D guesses (`cos 0.13`) into coherent vocal glides (`cos 0.68`).
2. **Real codecs have biological-scale latency:** Compensating `VCTK.ts`'s **640 ms** round-trip group delay was essential before self-hearing became coherent.
3. **Predictive coding thrives where backprop stops:** Treating the frozen, stochastic `cached_conv` codec as a physical plant let `SensorimotorPCN` both calibrate motor commands and denoise the ear locally.

