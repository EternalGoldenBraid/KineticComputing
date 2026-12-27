---
nav: "Sonify: learned pose-voice space"
date: 2026-12-27
parent: research/asana-sound-vocabulary
status: proposal
---

# Learned pose–voice space for sonification

**Status: proposal, draft for review.** Nothing is built. Idea from Nicklas; drafted by Helm, reviewed & sharpened by Plumb.

- **Accepted decision (Nicklas, 2026-12-27):** Use **BEAT** (`haiyangliu0/BEAT`, Apache-2.0) for Milestone 1 data check (1 speaker, ~1 h English paired speech + body/hand/face). All other design choices and milestones below remain **proposal**.

## Idea

Today the sonifier maps pose to sound by hand-written rules (node motion drives sine or cello-modal voices). Instead, learn a joint space of **body pose** and **speech spectrogram** from recorded people speaking, then sample speech-like sound from that space with live pose. The learned space is a warped spectral basis: it only contains sounds a human voice makes in one language (English first), so pose moves through voice-like sound rather than through raw sine frequencies.

## Model: masked two-stream, BERT style

Two token streams on a shared time axis:

| Stream | Input | Tokens |
|---|---|---|
| Pose | pose-graph node states per frame (positions, velocities; hands, body, face as available) | quantised or continuous embeddings per frame |
| Audio | log-mel spectrogram frames | quantised (codebook) or continuous embeddings |

Training: mask random frames or whole spans in one stream and predict them from the other stream plus the unmasked context of both. Modes:

- **pose → audio** (mask all audio): the sonification direction, run causally for live use.
- **audio → pose** (mask pose): diagnostic; shows what the audio tells us about the body.
- **random mask**: the default, so one model supports both and fills gaps.

Output: predicted mel frames, turned into a waveform by a pretrained vocoder (an off-the-shelf neural vocoder, not trained here).

## What to expect (honest)

- Body motion constrains **prosody** (timing, emphasis, loudness, pitch movement) far more than phonemes. Co-speech gesture does not specify words. Face and mouth motion constrain phonemes most, if face tracking is in the pose stream.
- Pose → audio is one-to-many. A deterministic regressor averages to a mush; use a distribution (sampled tokens) or accept a smoothed prosodic voice first.
- The result is likely voice-like texture driven by body, not intelligible speech. That is still the aim: a constrained, voice-shaped instrument.

## Data

Needs synchronised English speech audio and body/hand/face pose. Verified candidates (checked against primary sources; **no data is downloaded until Nicklas accepts a candidate**):

| Candidate | Modalities & size | Licence | Access & caveats |
|---|---|---|---|
| **BEAT** (`haiyangliu0/BEAT`) | 76 h total (**60 h English**), 30 speakers (self-talk + conversation); synchronised audio, 3D mocap body + fingers, 52D facial blendshapes | **Apache-2.0** | Direct download on Hugging Face (can fetch a single speaker / ~2 h subset). Mocap skeleton + blendshapes differ from MediaPipe (`mp_pose33`/`hand21`/`face10`), so requires joint mapping or offline-only validation first. |
| **Self-recorded / MediaPipe webcam** | ~1 h single-speaker English recorded through our own `CameraWorker` + mic | Owned by us | Zero domain gap to live `kinetic-sonify` (`mp_pose33` + `hand21` + `face10` in sync), zero licence friction; directly tests the single-speaker ("personal instrument") regime. |
| **Talking With Hands 16.2M** | ~20 h dyadic English conversation mocap (body + fingers, 32 sessions); audio in 17 sessions | CC-BY-NC 4.0 | Archived repo; no facial motion; portions of audio are masked for privacy. Strictly weaker than BEAT for Milestone 1. |
| **TED-Gesture** | ~106 h of shots of interest (1,766 TED talks), pre-extracted OpenPose poses (1.1–13.3 GB) | Code MIT / video copyright TED | **Audio/video not distributed** due to copyright — requires scraping YouTube via `video_ids.txt` (link rot and frame-sync drift risk). |
| **LRS2** (Oxford–BBC) | ~50 GB cropped BBC face tracks + English speech | Non-commercial academic | Requires signed BBC R&D Data Sharing Agreement + password; face only (no body/hands). |
| **VoxCeleb2** | 1M+ celebrity utterances | CC-BY-SA metadata | **Official downloads removed** from Oxford VGG site. |
| **Trinity Speech-Gesture** | Monologue English mocap + audio | *Unverified* | Official site (`trinityspeechgesture.scss.tcd.ie`) unreachable at check time. |

**Recommendation for Milestone 1:** start with either a **1–2 h English subset of BEAT** (Apache-2.0, body + hands + face in one clean sync) or a **1 h self-recording through our own MediaPipe pipeline** (zero sensor mismatch for live play).

## Relation to predictive coding

Nicklas notes temporal predictive coding is probably too heavy for this step. Start with the simplest sequence model that does masked prediction (a small transformer or a GRU); keep the interface (two token streams, masks) fixed so a temporal predictive-coding network can replace it later and be compared on the same task. This keeps the model decoupled from the inference method.

## Baselines, metrics & milestones (proposal)

Align both streams on a shared 50 Hz grid (20 ms hop — standard for pretrained neural vocoders such as HiFi-GAN / Vocos — with pose kinematics resampled to 50 Hz).

### Trivial baselines (must beat all four)

1. **Mean prior:** predict the training-set mean log-mel (or mean pose) at every masked frame.
2. **Shuffled-pose control:** feed real pose from a *different* utterance. Critical sanity check — catches a model that ignores pose and generates generic speech-like mel frames.
3. **Energy-only regressor:** map scalar pose speed / kinetic energy to mel frame loudness. Tests whether pose *geometry* adds anything beyond raw movement energy.
4. **Static nearest neighbour:** retrieve the training mel frame whose pose vector is closest to the query frame. Tests whether temporal context beats frame-wise lookup.

### Metrics

- **Pose → Audio (sonification direction):**
  - *Spectral:* masked-frame log-mel L1 / RMSE and multi-resolution STFT distance after vocoding.
  - *Prosodic:* Pearson $r$ of framewise RMS energy envelope and voiced $\log F_0$ (pitch contour), plus voicing F1 (speech vs. silence predicted from pose).
  - *Anti-mush check:* ratio of generated-to-ground-truth framewise spectral variance (detects mode-averaging collapse).
  - *Pose-part ablation:* evaluate `body only`, `body + hands`, `face only`, and `body + hands + face` (mapping directly to `mp_pose33`, `hand21`, `face10`).
- **Audio → Pose (diagnostic direction):** masked-frame joint RMSE (MPJPE) and joint-velocity correlation against mean and shuffled-audio baselines.
- **Live budget (Milestone 4 only):** real-time factor $\text{RTF} < 1$ and end-to-end causal latency $< 80\,\text{ms}$ (pose frame → model → streaming vocoder chunk) so it stays playable as an instrument.

### Milestones

1. **Data check (done — [BEAT M1 report](/experiments/2026-12-27-beat-m1-data-check)):** pulled 59 clips (61.5 min, 1.31 GB) of speaker `1_wayne` from BEAT (`Apache-2.0`), extracted 184,388 paired 50 Hz frames (`log-mel + 75-joint 3D BVH + 51D ARKit face`, 0 NaNs), audited sync, and caught two data quirks (3 clips with shorter BVH; consistent −140 ms mouth-speed lag vs. +320 ms hand lead).
2. **Baseline (done — [BEAT M2 report](/experiments/2026-12-27-beat-m2-baseline)):** trained 1.45M–1.60M-param masked two-stream Transformers (bidirectional and strictly causal 0 ms lookahead) on 47/6/6 clip splits of `1_wayne`. Every learned model beat all four trivial baselines (`mean`, `energy-only`, `static NN`, `shuffled pose`); `face` reached `RMS r = 0.81` (`mel L1 = 2.37`), `body` alone reached `RMS r = 0.64` (`3.13`), and causal `body+hands` matched bidirectional (`3.29` vs. `3.24`) at ~8 ms/frame CPU latency.
3. **Listening test & laptop CPU check (done — [BEAT M3 Vocos report](/experiments/2026-12-27-beat-m3-vocos)):** trained causal and bidirectional models directly on pretrained `charactr/vocos-mel-24khz` (100-bin mel, 93.75 Hz, +140 ms face alignment). `all_causal` (0 ms lookahead) matched bidirectional (`RMS r = 0.812`, `MR-STFT = 1.35` vs. `2.24` shuffled, `0.61` oracle), `body_causal` reached `RMS r = 0.631` (`MR-STFT = 1.72`), and end-to-end laptop CPU streaming (`Transformer + Vocos`, 8 threads) ran at **`20.0 ms` compute / `62.6 ms` end-to-end (`RTF = 0.47`)** — under the `< 80 ms` budget without needing an external accelerator board. 24 kHz WAV samples are in `data/beat_m3/samples/` for listening review.
4. **Live (proposal — next):** wire causal pose → Vocos streaming into `kinetic-sonify` (mapping live MediaPipe pose/face features to the trained model, or fine-tuning on a short self-recording to eliminate BEAT → MediaPipe sensor mismatch) once Milestone 3 listening samples are judged promising.

## Open questions

- Which pose parts carry the signal: face, hands, body?
- Discrete tokens (codebook) or continuous embeddings?
- How much data before the learned space beats the hand-coded mapping by ear?
- Speaker dependence: one speaker (personal, like the kinetic-language vision) or many?
- Live causality: how much lookahead can sound tolerate?
- Does it replace the node-voice mapping, or sit beside it as a second voice mode?
