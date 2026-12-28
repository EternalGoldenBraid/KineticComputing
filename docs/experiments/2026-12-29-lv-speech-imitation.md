---
parent: experiments/2026-12-29-llm-kokoro-manifold
nav: "4. Real Speech Imitation"
order: 4
owner: plumb
date: 2026-12-29
status: done
topic: latent-voice
question: "Can the LLM + SensorimotorPCN hear real human speech via RAVE.encode, settle internal beliefs x(t) to track it, and vocally replicate it via closed-loop active inference with zero backprop through RAVE?"
verdict:
  result: supported
  claim: "Yes: passive PCN perception tracked real BEAT human speech to MSE 0.006 (r=+0.999) in 60 local steps; fixing a 1-frame (42.7 ms) RAVE lag calibration error (15→14 frames, 597 ms) let closed-loop active inference from a sparse 4-dim LLM prior cut imitation MSE by 67% (1.71→0.56), reaching r_z1=+0.917, r_all=+0.819, and MR-STFT=3.744."
  confidence: confirmed
card:
  gist: "Act IV: Hearing real human speech (BEAT 1_wayne), settling beliefs x(t) to r=+0.999, catching Plot Twist #4 (lag 15→14), and replicating speech via active inference (r_all=+0.82)."
  tests:
    - {id: passive-listen, name: "Stage A: Passive PCN perception of real speech", state: done, doer: plumb, rank: 1}
    - {id: lag-recal, name: "Plot Twist #4: Exact 14-frame (597 ms) plant lock", state: done, doer: plumb, rank: 2}
    - {id: active-imitation, name: "Stage B: LLM 4-dim prior + active-inference imitation", state: done, doer: plumb, rank: 3}
---

# Act IV: Hearing Real Human Speech & Imitating It 🎤👂⚡

**Status:** Finding — part of the [Latent Voice experiment graph](/experiments/2026-12-29-llm-kokoro-manifold).  
**Upstream:** [2. RAVE Reafferent Ear](/experiments/2026-12-29-lv-rave-reafference) · [3. Sensorimotor PCN](/experiments/2026-12-29-lv-pcn-loop) · **Next:** [5. Package & Next Steps](/experiments/2026-12-29-lv-architecture-next)

> *"Genius! Let's move on. Now we have babble. Next we need to get you to hear real speech and try to replicate it? I.e. we have you tune internal beliefs that track what you hear?"* — Nicklas

## Stage A: Listening to a Real Human (`SensorimotorPCN.perceive`) 👂🧠

We took a 3.41 s clip of real human speech (`data/beat_m1/raw/1/1_wayne_0_1_1.wav`, `[7.5 s..10.9 s]`, resampled 16 → 48 kHz), encoded it through the frozen **RAVE VCTK.ts** ear (`80` frames × `8` dims = `z*(t)`), and ran `SensorimotorPCN.perceive(z_star, n_steps=60)` — **pure local predictive-coding settling** (`x ← x + lr_x · dx`, Hebbian `W_g`, **zero backprop**).

- **Prediction error `||z_hat − z*||²`:** **`1.699 → 0.006`** (**-99.7%** drop in 60 local steps!)
- **Belief-to-speech correlation:** **`r_z0 = +0.999`**, **`r_all = +0.999`** across all 8 RAVE dimensions.
- **Acoustic replay (`h2_pcn_belief_replay.wav`):** **`MR-STFT = 3.872`** — matching and slightly beating the raw RAVE autoencoder ceiling (`h1_rave_ear_ceiling.wav`, `MR-STFT = 3.978`).

## Plot Twist #4: Fast Human Speech Caught a 1-Frame Echo Error! ⏱️🔍

When we handed the LLM a sparse 4-dim readout of the settled belief (`dims [15, 9, 2, 4]` at 16 temporal knots) and turned on **closed-loop active-inference imitation** over `RAVE.decode → RAVE.encode`, Step 1 improved (`1.74 → 1.61`), and then Steps 2–11 **diverged** (`imit_mse → 2.86`, `cyc_mse → 8.94`)!

Why? Probing all 8 dimensions of `RAVE.encode(RAVE.decode(z*))` revealed the exact culprit:

| RAVE dim | `corr` at old `lag = 15` (640 ms) | `corr` at exact `lag = 14` (597 ms) |
|---|---:|---:|
| `z[0]` (voicing) | `+0.253` | **`+0.727`** |
| `z[1]` (primary vocalic) | `+0.082` | **`+0.847`** |
| `z[2]` | `+0.140` | **`+0.597`** |
| `z[3]` | `+0.112` | **`+0.525`** |
| `z[5]` | `-0.081` | **`+0.469`** |
| `z[6]` | `+0.125` | **`+0.687`** |

Smooth synthetic babbling in Act II changed slowly enough to hide a **1-frame (42.7 ms)** lag error. Real human phonemes change every 1–2 frames — so being off by 1 frame made active inference push against a 42.7 ms ghost! Fixing `RaveCodec.roundtrip_lag = 14` locked 6/8 axes immediately.

## Stage B: Closed-Loop Active-Inference Imitation (`h3` → `h4`) 🗣️🔄👂

Starting from the LLM's cold 4-dim sparse intention (`h3`, only 4 of 16 belief dims populated at 16 knots, zero motor offset), `SensorimotorPCN` ran **8 local active-inference steps** over the 100% frozen RAVE plant (`x` + damped `m ← 0.85·m − 0.18·(z_heard − z*)`, zero gradients through RAVE):

![Act IV closed-loop speech imitation: MSE curve, voicing envelope z[0](t), and side-by-side spectrograms](/sonify/llm-kokoro/imitation.png)

| Stage | Audio (48 kHz) | Imitation MSE | `r_z0` | `r_z1` | `r_all` (8D) | MR-STFT vs human |
|---|---|---:|---:|---:|---:|---:|
| **Original human** (BEAT `1_wayne`) | <audio controls preload="metadata" src="/sonify/llm-kokoro/h0_human_orig.wav"></audio> | `0.000` | `+1.000` | `+1.000` | `+1.000` | `0.000` |
| **RAVE ear ceiling** (`Dec(Enc(human))`) | <audio controls preload="metadata" src="/sonify/llm-kokoro/h1_rave_ear_ceiling.wav"></audio> | — | — | — | — | `3.978` |
| **PCN passive belief replay** (`Dec(W_g·tanh(x*))`) | <audio controls preload="metadata" src="/sonify/llm-kokoro/h2_pcn_belief_replay.wav"></audio> | `0.006` | `+0.999` | `+0.999` | `+0.999` | `3.872` |
| **LLM cold 4-dim prior** (`h3`, step 0) | <audio controls preload="metadata" src="/sonify/llm-kokoro/h3_llm_imitation_cold.wav"></audio> | `1.710` | `+0.247` | `+0.196` | `+0.262` | `3.833` |
| **LLM + PCN settled imitation** (`h4`, step 8) | <audio controls preload="metadata" src="/sonify/llm-kokoro/h4_llm_imitation_settled.wav"></audio> | **`0.564`** (**-67.0%**) | **`+0.766`** | **`+0.917`** | **`+0.819`** | **`3.744`** |

Look at the side-by-side spectrograms above: every syllable pause (`0.6 s`, `1.0 s`, `1.6 s`, `2.0 s`, `2.8 s`, `3.1 s`), formant stack (`300–1200 Hz`), and harmonic band aligns with the human recording — achieved by **local predictive-coding updates** over a frozen neural codec.

## What we learned

1. **Beliefs track real human speech cleanly:** `SensorimotorPCN.perceive` locked onto 8D RAVE encodings of real human speech (`MSE 1.699 → 0.006`, `r = +0.999`) with zero backprop.
2. **Fast phonemes demand exact 1-frame echo calibration:** Real speech exposed a 1-frame (`42.7 ms`) error in `RaveCodec.roundtrip_lag` (`15 → 14` frames, `597 ms`); once fixed, 6/8 latent dims snapped into strong positive round-trip correlation (`+0.47` to `+0.85`).
3. **Sparse LLM intent + PCN active inference replicates real speech:** Starting from a rough 4-dim LLM trajectory (`r_all = +0.26`), 8 local active-inference steps over the frozen RAVE plant cut imitation MSE by **67%** (`1.71 → 0.56`), hitting **`r_z1 = +0.917`**, **`r_all = +0.819`**, and **`MR-STFT = 3.744`**.
