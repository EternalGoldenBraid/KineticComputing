---
parent: research/sonify-learned-pose-voice
nav: "BEAT M2: baseline & ablations"
owner: helm-kinetic-dev
date: 2026-12-27
status: done
verdict:
  result: supported
  claim: "A compact 1.6M-parameter masked two-stream Transformer trained on 1 h of BEAT speaker 1_wayne beats all four trivial baselines (mean prior, energy-only, static NN, shuffled-pose control) in both bidirectional and strictly causal (0 ms lookahead) modes; face carries the strongest spectral/prosodic signal (RMS r = 0.81, mel L1 = 2.37), upper body alone already reaches RMS r = 0.64, and causal body+hands loses virtually nothing vs. bidirectional."
  confidence: measured
topic: sonification
question: "Does a small masked two-stream Transformer learn a genuine pose → speech-mel mapping on BEAT that beats trivial and shuffled-pose baselines, how much signal comes from body vs. hands vs. face, and does a strictly causal live-ready variant hold up?"
---

# BEAT Milestone 2: Masked two-stream baseline, ablations & causal live check

2026-12-27. **Finding (measured on held-out BEAT clips).** Parent proposal: [Learned pose–voice space](/research/sonify-learned-pose-voice). Prerequisite: [BEAT M1 data check](/experiments/2026-12-27-beat-m1-data-check). Code: `src/kineticcomputing/sonify/pose_voice.py`, `src/kineticcomputing/sonify/pose_voice_train.py`. Checkpoints and sample WAVs live locally in gitignored `data/beat_m2/`.

## Setup

- **Split (clip-level, zero leakage):** 59 clips of speaker `1_wayne` (`184,388` frames at 50 Hz) split deterministically into **47 train / 6 val / 6 test** clips (`1_wayne_0_107_107`, `116`, `18`, `27`, `36`, `45`).
- **Causal pose features:** root-relative 3D joint positions (minus `Hips`) plus strictly causal backward finite-difference velocities at 50 Hz (`body`: 16 upper-body joints = 96D; `body_hands`: 62 upper-body + finger joints = 378D; `face`: 51 ARKit blendshapes + vel = 102D; `all`: 480D). Standardised on the train split only.
- **Model:** 4-layer Pre-LN Transformer encoder (`d_model=192`, `6` heads, `ffn=512`, `dropout=0.1`, **1.45M–1.60M parameters**) over concatenated `[pose, logmel]` 50 Hz streams (`win_len=150` frames = 3.0 s). Trained for 30 epochs × 80 steps (batch 64, ~45–54 s per model on a single RTX 5090) with mixed BERT-style masking (45% pose→audio, 20% audio→pose, 35% random contiguous spans) and `L1 + 0.5·MSE + 0.25·Δt-L1` loss on masked frames.
- **Causal variant (`causal=True`):** attention mask blocks all future time steps (`t_j > t_i`) across both streams — **0 ms lookahead**, verified by unit assertion (`max diff = 0.0` when mutating future pose).

## Pose → Audio results (held-out test split, 6 clips)

| Model / baseline | Causal (0 ms) | Log-mel L1 (↓) | Log-mel RMSE (↓) | Prosodic RMS *r* (↑) | Voicing F1 (↑) | Spectral var ratio (anti-mush) |
|---|---:|---:|---:|---:|---:|---:|
| **Mean prior** | — | 3.90 | 4.68 | 0.00 | 0.87 | 0.00 |
| **Energy-only** (causal ridge) | yes | 3.70 | 4.47 | 0.37 | 0.82 | 0.09 |
| **Static NN** (frame lookup) | yes | 4.73 | 6.08 | 0.28 | 0.80 | 1.08 |
| **Shuffled pose** (control, `all_bidir`) | no | 4.55 | 5.84 | 0.13 | 0.77 | 0.72 |
| **Body only** (16 joints) | no | 3.13 | 4.04 | 0.64 | 0.90 | 0.39 |
| **Body + hands** (62 joints) | no | 3.24 | 4.15 | 0.58 | 0.89 | 0.35 |
| **Face (raw)** (51 blendshapes) | no | 2.37 | 3.19 | 0.81 | 0.94 | 0.67 |
| **Face (+140 ms aligned)** | no | **2.34** | **3.15** | **0.81** | **0.94** | 0.66 |
| **All** (body + hands + face) | no | 2.38 | 3.22 | 0.81 | 0.93 | **0.71** |
| **All (causal)** | **yes** | 2.92 | 3.84 | 0.73 | 0.93 | 0.49 |
| **Body + hands (causal)** | **yes** | 3.29 | 4.30 | 0.57 | 0.89 | 0.47 |

![BEAT Milestone 2 baselines and pose-part ablations](/sonify/beat-m2-baselines.png)

![Held-out clip spectrograms and energy envelopes](/sonify/beat-m2-spectrograms.png)

## Key findings

1. **All learned models beat all four trivial baselines.** The shuffled-pose control collapses (`mel_l1 = 4.55`, `RMS r = 0.13`) while keeping the same spectral variance (`0.72`), proving the model is genuinely driven by the pose stream rather than generating pose-independent speech.
2. **Pose-part hierarchy matches the physical hypothesis:**
   - **Face** carries the strongest spectral and prosodic signal (`mel_l1 = 2.37`, `RMS r = 0.81`, `voicing F1 = 0.94`).
   - **Upper body (16 joints)** alone already recovers strong speech phrasing and loudness (`mel_l1 = 3.13`, `RMS r = 0.64`, `voicing F1 = 0.90`).
   - Adding 46 extra finger joints (`body_hands`, 378D) slightly overfits relative to `body` (96D) on 1 h of data (`3.24` vs. `3.13`), suggesting a compact upper-body + wrist/hand summary is better than raw finger coordinates at this data scale.
3. **Causal live mode works — and exposes the M1 face lag visually:**
   - `body_hands_causal` (`mel_l1 = 3.29`, `RMS r = 0.57`) matches `body_hands_bidir` (`3.24`, `0.58`) almost identically, because co-speech hand motion naturally *leads* speech by ~320 ms (M1 finding).
   - `all_causal` drops from `2.38` to `2.92` (`RMS r = 0.73`) largely because BEAT's ARKit face stream *lags* studio audio by ~140 ms (visible as a ~150 ms onset shift in the spectrogram plot above), which a 0 ms-lookahead model cannot peek ahead to undo. Shifting face by `+140 ms` also boosts the diagnostic `audio → pose` velocity correlation on face from `0.018` to **`0.273`**.
4. **Formant-envelope smoothness (why a neural vocoder matters for M3):**
   - Visual inspection of the predicted spectrograms shows clean phrase timing and broad formant contours, but smoothed fine pitch harmonics (`var_ratio = 0.49–0.71`) — the expected signature of deterministic L1+MSE regression on a one-to-many mapping.
   - Sample 12 s Griffin-Lim WAVs were exported locally (`data/beat_m2/samples/`) for quick sanity checks, and a pretrained neural vocoder (e.g. **Vocos** or **HiFi-GAN**) is the clean next step for Milestone 3 listening tests.
5. **Diagnostic audio → pose:** `all_bidir` and `body_bidir` beat both the mean-pose and shuffled-audio baselines on held-out `MPJPE` (`43.0 mm` vs. `44.4 mm` mean and `46.4 mm` shuffled on 16-joint upper body), confirming weak-but-real bidirectional coupling.
6. **Live CPU latency check:** single-step causal inference of the 1.6M-parameter `all_causal` checkpoint with a 2.0 s (`100`-frame) context window runs in **7.95 ms median** (8.23 ms p95) on CPU (**RTF = 0.40** at 50 Hz, well inside the `< 80 ms` causal budget even without KV-caching). Benchmarking on the live laptop alongside MediaPipe + streaming vocoder is the next hardware check before deciding whether an accelerator board is needed.
