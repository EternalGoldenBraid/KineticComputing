---
parent: research/index
nav: "WP5 multimodal"
status: proposed
date: 2026-12-21
---

# WP5: multimodal kinematic inference on one recorded sequence

**Status: proposed.** Separate from the Bayesian experiments in WP2–WP4; it reuses their model vocabulary but does not block or depend on them.

## Objective

Establish one common representation of

1. **kinematic state** (skeleton, joint states over time),
2. **sensor observations** (IMU, camera, mocap reference),
3. **spatial constraints** (bone lengths, joint limits, sensor-to-segment placement, camera geometry),
4. **temporal dynamics** (motion prior over state),

using a single short recorded sequence, and make it visible in adr-docs. No inference algorithm is chosen here.

## Candidate data

| | TotalCapture (primary) | AIST++ / AIST Dance DB (secondary) |
| --- | --- | --- |
| Content | 5 subjects; ROM, walking, acting, freestyle, 3 repeats each | Street dance, 10 genres, 40 dancers |
| Sensors | 8 HD cameras at 60 Hz, IMUs, Vicon ground truth, synchronized | Up to 9 cameras; no real IMUs, so IMUs would be synthesized from the 3-D motion |
| Ground truth | Independent Vicon | Reconstructed 3-D motion (not independent of the video) |
| Licence (from project page) | Free for research only; non-commercial; no redistribution; cite the paper and site; registration, agreement confirmed by a senior representative of the organisation | Terms of use apply; citation of the ISMIR 2019 paper required; terms page **not yet read** |
| Size | ~1.9 M frames in total | Full database 515 GB; filtered download available |

**Verified so far (2026-12-21):** the TotalCapture project page and the AIST page. **Not verified:** that raw (unprocessed) IMU streams are included and in what format, and the exact registration procedure. The TotalCapture data page returned 401 without registration, so both need a registered request. Until then, "raw IMU available" is an assumption.

## Constraints from the licences

- Do not redistribute: no data, derived frames or videos in this repo or on GitHub. Keep data outside the repo (`data/` is gitignored) and publish only code, metadata and our own derived plots if the terms allow it.
- Check with Nicklas who can sign the agreement, since it needs an organisational representative.
- Cite both papers and link the repositories in anything published.

## Steps

1. Request TotalCapture access; read the AIST terms of use. (Nicklas)
2. Fetch **one short sequence only** (one subject, one take, a few seconds to a minute; one or two camera views). Record the file list, sizes and formats in an experiment page.
3. Confirm: raw IMU channels, sampling rates, calibration, time sync between IMU, video and Vicon.
4. Define the common representation (a page plus a DocGraph): skeleton joints and segments, state per time step, an observation record per sensor with its frame and uncertainty, constraint factors.
5. Visualize in adr-docs: skeleton graph, sensor-to-segment mapping, timeline of modalities, one plotted channel against ground truth.
6. Fallback if access stalls: AIST++ one clip with synthetic IMUs, clearly labelled as synthetic.

## Done when

One sequence is loaded, its modalities are aligned on one clock, and the representation page and graph are reviewed.

## Out of scope

Training models, full-dataset processing, choosing between filtering, smoothing or learned estimators, real-time use.
