---
nav: "Sonify: learned pose-voice space"
date: 2026-12-27
parent: research/asana-sound-vocabulary
status: proposal
---

# Learned pose–voice space for sonification

**Status: proposal, draft for review.** Nothing is built. Idea from Nicklas; drafted by Helm.

## Idea

Today the sonifier maps pose to sound by hand-written rules (node motion drives sine voices). Instead, learn a joint space of **body pose** and **speech spectrogram** from recorded people speaking, then sample speech-like sound from that space with live pose. The learned space is a warped spectral basis: it only contains sounds a human voice makes in one language (English first), so pose moves through voice-like sound rather than through raw sine frequencies.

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

Needs synchronised speech audio and body or face pose. Candidates to check (from memory, **not verified**; licences and sizes unchecked): co-speech gesture sets such as BEAT, TED-Gesture, Trinity; audiovisual speech sets for the face (for example LRS or VoxCeleb). Alternative: extract pose from ordinary talking-head video with our own pose estimators, which gives pose and audio in sync with no mocap. We only need a small set first. No data is downloaded until Nicklas accepts a candidate.

## Relation to predictive coding

Nicklas notes temporal predictive coding is probably too heavy for this step. Start with the simplest sequence model that does masked prediction (a small transformer or a GRU); keep the interface (two token streams, masks) fixed so a temporal predictive-coding network can replace it later and be compared on the same task. This keeps the model decoupled from the inference method.

## Milestones (proposal)

1. **Data check:** pick one dataset, confirm licence and sync, extract 1 h of paired pose and mel. Report counts and quality.
2. **Baseline:** audio → pose and pose → audio on held-out speakers, against trivial baselines (mean, nearest neighbour in time, pose-energy → loudness).
3. **Listening test:** vocoded output from pose-only input, by ear, with the hand-coded sonifier as reference.
4. **Live:** causal pose → mel with latency budget, in the sonifier app. Only after 3 looks promising.

Metrics: mel reconstruction error on masked frames, correlation of predicted loudness and pitch contour with the true one, and ablation of pose parts (hands, body, face).

## Open questions

- Which pose parts carry the signal: face, hands, body?
- Discrete tokens (codebook) or continuous embeddings?
- How much data before the learned space beats the hand-coded mapping by ear?
- Speaker dependence: one speaker (personal, like the kinetic-language vision) or many?
- Live causality: how much lookahead can sound tolerate?
- Does it replace the node-voice mapping, or sit beside it as a second voice mode?
