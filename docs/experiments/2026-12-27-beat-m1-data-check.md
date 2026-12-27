---
parent: research/sonify-learned-pose-voice
nav: "BEAT M1: data check"
owner: plumb
date: 2026-12-27
status: done
verdict:
  result: supported
  claim: "1.02 h (59 clips, 184,388 frames at 50 Hz) of BEAT speaker 1 (1_wayne, Apache-2.0) extracts cleanly with zero NaNs and strong cross-modal sync; two real data quirks were caught (3 clips have shorter BVH than WAV/face, and mouth blendshape speed lags audio by ~140 ms across all 59 clips)."
  confidence: measured
topic: sonification
question: "Does a ~1 h single-speaker subset of BEAT extract cleanly onto a shared 50 Hz pose + face + log-mel grid, and how well are the streams time-aligned?"
---

# BEAT Milestone 1: 1-hour data check & sync audit

2026-12-27. **Finding (measured on real BEAT data).** Parent proposal: [Learned pose–voice space](/research/sonify-learned-pose-voice). Code: `src/kineticcomputing/sonify/beat_m1.py`. Raw and extracted tensors stay local in gitignored `data/beat_m1/`.

## Summary

- **Dataset & licence verified:** `haiyangliu0/BEAT` (`beat_english_v0.2.1`, speaker `1_wayne`), licence **Apache-2.0** (confirmed in the Hugging Face dataset card). Speaker 1 has 130 clips total (5.11 GB, ~4.0 h).
- **Bounded subset pulled:** 59 self-talk clips (**61.46 min / 1.02 h**, 1.31 GB on disk), yielding **184,388 paired 50 Hz frames** (20 ms hop).
- **Stream schemas & integrity:**
  - Audio (`.wav`): 16 kHz mono `int16` → 80-band log-mel (50–7600 Hz, 50 ms Hann window, 20 ms hop) + RMS loudness.
  - Body/hands (`.bvh`): 120 Hz, 75 joints (`Xrotation Yrotation Zrotation`), forward kinematics to 3D metres (`Head - Hips` median **0.668 m**).
  - Face (`.json`): 60 Hz, 51 ARKit blendshapes.
  - **Non-finite values:** **0** across all 184,388 frames of log-mel, 3D pose, and face blendshapes.

## Two real data quirks caught

1. **Stream-length mismatch on 3 of 59 clips:** 56 clips match across WAV, BVH, and face JSON within **≤ 16.7 ms** (1 face frame). Three clips have a shorter BVH than WAV/JSON:
   - `1_wayne_0_118_118`: WAV/face `47.000 s`, BVH `43.215 s` (**−3.79 s**)
   - `1_wayne_0_40_40`: WAV/face `67.000 s`, BVH `65.889 s` (**−1.11 s**)
   - `1_wayne_0_32_32`: WAV/face `75.000 s`, BVH `74.814 s` (**−0.19 s**)
   - Milestone 2 training should drop or explicitly verify tail-vs-head truncation on clips with `|dur_wav - dur_bvh| > 50 ms`.
2. **Consistent ~140 ms face-blendshape lag vs. ~320 ms hand-gesture lead:**
   - Across all 59 clips, **mouth blendshape speed** peaks sharply at **Δt = −140 ms** (IQR `−160 .. −100 ms`, median peak `r = 0.29`, zero-lag `r = 0.26`), where negative Δt means audio precedes the face stream. This is consistent with iPhone ARKit LiveLink capture latency relative to the studio microphone and should be checked/compensated before training face-conditioned models.
   - **Hands (L/R wrist 3D speed)** peak at **Δt = +320 ms** (`r = 0.15`; upper body at **+360 ms**, `r = 0.11`): co-speech gesture leads vocal loudness by ~300 ms, which works in favour of a causal live pose → audio model (`< 80 ms` budget).

## Sync summary (n = 59 clips, 61.5 min)

| Motion feature vs. speech RMS (dB) | Median-curve peak `r` | Peak lag Δt (ms) | `r` at 0 ms | Per-clip peak `r` (median, IQR) | Per-clip peak lag (median, IQR) |
|---|---:|---:|---:|---|---|
| Face: mouth blendshape speed | **0.295** | **−140** | 0.262 | 0.303 (`0.276..0.326`) | −140 ms (`−160..−100`) |
| Face: `jawOpen` | 0.151 | +60 | 0.144 | 0.178 (`0.141..0.235`) | +60 ms (`−80..+280`) |
| Hands: L/R wrist 3D speed | 0.151 | **+320** | 0.077 | 0.194 (`0.146..0.240`) | +200 ms (`−60..+460`) |
| Upper body: 16-joint 3D speed | 0.113 | +360 | 0.042 | 0.164 (`0.117..0.220`) | +120 ms (`−590..+400`) |

*Lag convention: positive Δt means motion leads speech loudness; negative Δt means speech loudness leads motion.*

## Sanity figures

### Aligned 15 s clip excerpt (`1_wayne_0_3_3`, 10–25 s)

![Aligned 15 s excerpt of BEAT speaker 1 showing 50 Hz log-mel spectrogram, speech RMS loudness, jawOpen blendshape, and hand/upper-body 3D speed](/sonify/beat-m1-clip-excerpt.png)

*Pause gaps (`t ≈ 2.1–2.8 s`, `6.6–7.5 s`, `12.6–12.9 s`) line up across all four rows; wrist speed ramps ~300 ms before speech resumes (e.g. `t ≈ 7.0 s` before the `7.5 s` onset).*

### Cross-correlation across all 59 clips

![Lagged cross-correlation between speech RMS loudness and face/hand/body motion across 59 BEAT clips, plus per-clip peak correlation vs lag scatter](/sonify/beat-m1-sync-xcorr.png)

*Left: median curve and IQR across all 59 clips. Right: per-clip peak `(lag, r)` scatter showing the tight −140 ms cluster for mouth speed (orange diamonds) versus the broader +200..+400 ms anticipation of hand/body gestures.*

## Stop point

Milestone 1 ends here. No model or neural vocoder has been built or added to dependencies. Ready for review before Milestone 2 (offline baselines + pose-part ablations on these extracted 50 Hz tensors).
