---
parent: experiments/2026-12-29-llm-kokoro-manifold
nav: "5. Package & Next"
order: 5
owner: plumb
date: 2026-12-29
status: planned
topic: latent-voice
question: "How is packages/latent_voice/ decoupled for standalone extraction, and how does SensorimotorPCN extend from self-hearing to imitating a real human voice?"
card:
  gist: "Standalone packages/latent_voice/ architecture and proposed Act IV: human voice imitation via active inference."
  tests:
    - {id: pkg-standalone, name: "Zero kineticcomputing imports & 4/4 unit tests", state: done, doer: plumb, rank: 1}
    - {id: human-imitation, name: "Act IV: imitate Nicklas's voice via RAVE.encode -> PCN", state: planned, doer: plumb, rank: 2}
---

# 4. Standalone Package & Next Episode: Voice Imitation 🎤📦

**Status:** Architecture implemented (`packages/latent_voice/`, 4/4 unit tests); Act IV human-voice imitation is a **proposal**.  
**Hub:** [Latent Voice Storyboard](/experiments/2026-12-29-llm-kokoro-manifold) · **Converges from:** [1. Blind Kokoro](/experiments/2026-12-29-lv-kokoro-blind), [2. RAVE Ear](/experiments/2026-12-29-lv-rave-reafference), [3. Sensorimotor PCN](/experiments/2026-12-29-lv-pcn-loop).

## Standalone Package (`packages/latent_voice/`)

Built with **zero `kineticcomputing` imports** and its own `pyproject.toml` so it can be detached into a standalone repository at any time:

| Module | Role | Feeds from / used by |
|---|---|---|
| `codecs/kokoro.py` (+ `_kokoro/`) | Bare 24 kHz Kokoro-82M `Decoder` + `TextEncoder` manifold builder | [1. Blind Kokoro](/experiments/2026-12-29-lv-kokoro-blind) |
| `codecs/rave.py` | 48 kHz matched `RaveCodec` (`decode`, `encode`, lag-aligned `plant()`) | [2. RAVE Ear](/experiments/2026-12-29-lv-rave-reafference) |
| `losses.py` | Differentiable `cycle_loss`, `mr_stft_loss`, exact-Euclidean `manifold_metrics` | Nodes 1, 2, 3 |
| `pcn.py` | `SensorimotorPCN` (perception + active inference + local Hebbian weights) | [3. Sensorimotor PCN](/experiments/2026-12-29-lv-pcn-loop) |
| `loop.py` | `speak_and_hear()`, `save_wav()`, `acoustic_telemetry()` | Nodes 2, 3 |
| `tests/test_latent_voice.py` | 4 fast model-free unit tests (cycle/STFT grads, exact manifold metrics, PCN settling) | Verified (`4/4` pass) |

## Proposed Act IV — Imitating a Human Voice 🎬❤️

Right now [3. Sensorimotor PCN](/experiments/2026-12-29-lv-pcn-loop) settles to an internally generated prior. To turn self-hearing into **dialogue / imitation**:

1. Record a short 3–5 s clip of Nicklas speaking (48 kHz mono).
2. Encode it through the exact same ear: $z^*(t) = \text{RAVE.encode}(\text{human\_wav})$.
3. Clamp $z^*(t)$ as the sensory target (or top-down prior) of `SensorimotorPCN` and run local active-inference settling over the frozen RAVE vocal tract — **no text, no transcript, pure latent imitation**.
4. Score convergence in both latent space ($\|z_{\text{heard}} - z^*\|^2$) and acoustic space (`mr_stft_loss(wav_out, human_wav)`).

## Open Questions

- **Temporal hierarchy:** Does a 2-level temporal PCN (slow phrase state $x^{(2)}$ predicting fast frame state $x^{(1)}$) capture prosody and syllable rhythm better than frame-independent $x(t)$?
- **Cross-codec bridge:** Can a lightweight PCN map between RAVE's 8D ear and Kokoro's PCA-16 voice so we get Kokoro's crisp phonetic articulation *with* RAVE's real-time ear?
- **Detach timing:** When should `packages/latent_voice/` split into its own GitHub repository?
