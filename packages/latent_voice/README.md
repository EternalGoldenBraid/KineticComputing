# `latent-voice` 🎙️👂

Standalone, detachable package for **latent-space speaking & hearing** — emitting raw latent trajectories into pretrained neural speech decoders (`RAVE`, `Kokoro-82M`), listening back through matched neural encoders (reafference), and closing the sensorimotor loop with **predictive coding nets (PCNs)**.

Zero imports from `kineticcomputing`; ready to split into its own repository at any time.

## Modules

- `latent_voice.codecs.rave` — `RaveCodec` (48 kHz matched voice `decode` + ear `encode`, treated as a frozen physical plant).
- `latent_voice.codecs.kokoro` — `KokoroCodec` (24 kHz `Decoder(asr, F0, N, s)` + `TextEncoder` reference speech manifold).
- `latent_voice.losses` — Differentiable `cycle_loss`, `mr_stft_loss`, and `manifold_metrics`.
- `latent_voice.pcn` — `SensorimotorPCN`: predictive coding hierarchy sitting above a frozen codec plant, minimizing precision-weighted reafferent prediction error $\varepsilon = z_{\text{heard}} - \hat{z}$ without backpropagating through the codec.
- `latent_voice.loop` — `speak_and_hear()` reafference harness, WAV I/O, and acoustic telemetry.
