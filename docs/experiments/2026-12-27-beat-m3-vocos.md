---
title: "BEAT Milestone 3: Pretrained Vocos (24 kHz) & live laptop CPU benchmark"
---

# BEAT Milestone 3: Pretrained Vocos (24 kHz) & live laptop CPU benchmark

**Status:** Finding (Milestone 3 audio synthesis + local CPU latency benchmark complete; ready for listening evaluation before Milestone 4 live wiring).  
**Code:** `src/kineticcomputing/sonify/pose_voice_vocos.py`, `src/kineticcomputing/sonify/pose_voice_train.py`.

## Setup

- **Pretrained neural vocoder:** `charactr/vocos-mel-24khz` (13.53 M params, frozen). Operates on **100-bin log-mel spectrograms** at **24 kHz, hop 256 (93.75 Hz)**.
- **Data alignment:** same 47 / 6 / 6 clip split of BEAT speaker `1_wayne` (61.5 min). Pose kinematics and 51D ARKit blendshapes were linearly resampled from 50 Hz to Vocos's exact 93.75 Hz grid, and the ARKit face stream was shifted **+140 ms (+13 frames)** to remove the iPhone LiveLink lag measured in [Milestone 1](/experiments/2026-12-27-beat-m1-data-check).
- **Models:** same Pre-LN `MaskedPoseVoiceTransformer` (4 layers, $d = 192$, 6 heads, 1.46 M–1.61 M params, 35 epochs on CUDA, ~2 min each) trained directly against Vocos's exact 100-bin log-mel targets in both bidirectional and strictly causal (`0 ms` lookahead) modes.
- **Metrics:** held-out test set (6 clips) mel L1/RMSE, framewise RMS Pearson $r$, voicing F1, spectral variance ratio (`var_ratio`), and **multi-resolution STFT distance** (`mr_stft`, FFT sizes 512 / 1024 / 2048) computed on the actual 24 kHz waveforms decoded by Vocos.

## Quantitative results (6 held-out test clips, 24 kHz Vocos)

| Model | Causal | Params | Mel L1 ↓ | RMS $r$ ↑ | Voicing F1 ↑ | Var ratio | Vocos MR-STFT ↓ | Shuffled MR-STFT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Vocos oracle (GT mel → Vocos) | — | 13.5 M | 0.00 | 1.00 | 1.00 | 1.00 | **0.61** | — |
| Mean prior → Vocos | — | — | 1.96 | 0.00 | 0.874 | 0.00 | 3.37 | — |
| `all_bidir` (body+hands+face) | No | 1.61 M | **1.19** | **0.828** | **0.946** | 0.74 | 1.37 | 2.26 |
| `all_causal` (body+hands+face) | **Yes (0 ms)** | 1.61 M | 1.22 | 0.812 | 0.945 | 0.72 | 1.35 | 2.24 |
| `face_causal` (51D face only) | **Yes (0 ms)** | 1.46 M | **1.20** | **0.815** | **0.946** | 0.67 | **1.34** | 2.24 |
| `body_causal` (16 upper-body joints) | **Yes (0 ms)** | 1.46 M | 1.60 | 0.631 | 0.908 | 0.46 | 1.72 | 2.18 |

**Key findings:**

1. **Fixing the +140 ms face lag closes almost the entire causal gap.** `all_causal` (0 ms lookahead) reaches `RMS r = 0.812` and `MR-STFT = 1.35`, virtually matching bidirectional `all_bidir` (`0.828`, `1.37`). In live MediaPipe capture there is no LiveLink lag to remove, so causal live inference should operate in this near-bidirectional regime.
2. **Every model beats the shuffled-pose control by a wide margin** on decoded 24 kHz audio (`MR-STFT 1.34–1.72` vs. `2.18–2.26`; `RMS r 0.63–0.83` vs. `0.05–0.14`).
3. **Upper-body-only causal sonification (`body_causal`) works without any face input** (`RMS r = 0.631`, `voicing F1 = 0.908`, `MR-STFT = 1.72` vs. `3.37` mean prior and `2.18` shuffled), producing smoother vocalized contours driven purely by torso/arms/head motion.

## Held-out spectrogram comparison

![BEAT Milestone 3 Vocos 24 kHz spectrogram comparison](/sonify/beat-m3-vocos-spectrograms.png)

*First 10 s of held-out clip `1_wayne_0_107_107`. `All (causal, 0 ms)` tracks the ground-truth speech onsets, silences, and formant bands almost identically to `All (bidirectional)`; `Body only (causal)` tracks phrase boundaries and energy from upper-body motion alone; `Shuffled pose` is misaligned.*

## 24 kHz listening samples (playable in browser)

15 s held-out excerpts decoded by `charactr/vocos-mel-24khz` (encoded as 24 kHz MP3 for web playback; lossless 24 kHz WAVs are in local `data/beat_m3/samples/`).

### Clip A: `1_wayne_0_107_107` (matches spectrogram above)

| Variant | What it tests | Listen |
|---|---|---|
| Ground truth | Original BEAT recording | <audio controls preload="metadata" src="/sonify/samples/1_wayne_0_107_107_0_orig.mp3"></audio> |
| Vocos oracle | GT mel → Vocos (vocoder ceiling) | <audio controls preload="metadata" src="/sonify/samples/1_wayne_0_107_107_1_vocos_oracle.mp3"></audio> |
| `all_bidir` | Bidirectional body+hands+face → Vocos | <audio controls preload="metadata" src="/sonify/samples/1_wayne_0_107_107_2_all_bidir.mp3"></audio> |
| **`all_causal` (0 ms)** | **Live-causal body+hands+face → Vocos** | <audio controls preload="metadata" src="/sonify/samples/1_wayne_0_107_107_3_all_causal.mp3"></audio> |
| **`body_causal` (0 ms)** | **Live-causal upper-body only (16 joints, no face) → Vocos** | <audio controls preload="metadata" src="/sonify/samples/1_wayne_0_107_107_4_body_causal.mp3"></audio> |
| `face_causal` (0 ms) | Live-causal 51D face only → Vocos | <audio controls preload="metadata" src="/sonify/samples/1_wayne_0_107_107_5_face_causal.mp3"></audio> |
| Shuffled control | Wrong-clip pose → Vocos (sanity check) | <audio controls preload="metadata" src="/sonify/samples/1_wayne_0_107_107_6_shuffled.mp3"></audio> |

### Clip B: `1_wayne_0_18_18`

| Variant | What it tests | Listen |
|---|---|---|
| Ground truth | Original BEAT recording | <audio controls preload="metadata" src="/sonify/samples/1_wayne_0_18_18_0_orig.mp3"></audio> |
| Vocos oracle | GT mel → Vocos (vocoder ceiling) | <audio controls preload="metadata" src="/sonify/samples/1_wayne_0_18_18_1_vocos_oracle.mp3"></audio> |
| `all_bidir` | Bidirectional body+hands+face → Vocos | <audio controls preload="metadata" src="/sonify/samples/1_wayne_0_18_18_2_all_bidir.mp3"></audio> |
| **`all_causal` (0 ms)** | **Live-causal body+hands+face → Vocos** | <audio controls preload="metadata" src="/sonify/samples/1_wayne_0_18_18_3_all_causal.mp3"></audio> |
| **`body_causal` (0 ms)** | **Live-causal upper-body only (16 joints, no face) → Vocos** | <audio controls preload="metadata" src="/sonify/samples/1_wayne_0_18_18_4_body_causal.mp3"></audio> |
| `face_causal` (0 ms) | Live-causal 51D face only → Vocos | <audio controls preload="metadata" src="/sonify/samples/1_wayne_0_18_18_5_face_causal.mp3"></audio> |
| Shuffled control | Wrong-clip pose → Vocos (sanity check) | <audio controls preload="metadata" src="/sonify/samples/1_wayne_0_18_18_6_shuffled.mp3"></audio> |

## Live CPU latency benchmark (laptop, no GPU)

Measured end-to-end streaming inference (`all_causal_vocos.pt` + frozen `Vocos` 24 kHz) on the development laptop CPU (Intel Core Ultra 5 225U, PyTorch 2.9.1 CPU, chunk = 4 mel frames = **42.7 ms** audio, no KV cache or quantization yet):

| Threads | Context / Vocos window | Transformer (ms) | Vocos (ms) | Total compute (ms) | E2E latency (ms) | RTF ↓ |
|---:|---|---:|---:|---:|---:|---:|
| 12 (default) | 140 fr (1.49 s) / 64 fr | 34.9 | 18.8 | 53.7 | 96.4 | 1.26 |
| 8 | 140 fr (1.49 s) / 64 fr | 12.3 | 17.2 | 29.5 | **72.2** | **0.69** |
| **8** | **96 fr (1.02 s) / 32 fr** | **9.1** | **10.9** | **20.0** | **62.6** | **0.47** |
| 8 | 64 fr (0.68 s) / 24 fr | 6.2 | 8.7 | 14.9 | **57.6** | **0.35** |

**Verdict on hardware:** default 12-thread PyTorch suffers from hybrid P/E-core oversubscription (`53.7 ms`, `RTF = 1.26`), but pinning `torch.set_num_threads(8)` with a 1 s pose window and 32-frame Vocos receptive field drops compute to **20.0 ms** per 42.7 ms audio chunk (**`RTF = 0.47`**, **`62.6 ms` end-to-end latency**) — comfortably inside the `< 80 ms` live instrument budget **on the laptop CPU alone**, without needing an external accelerator board or KV-cache / ONNX optimization yet.
