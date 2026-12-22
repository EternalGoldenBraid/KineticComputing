---
parent: research/kinetic-interface
nav: "7.8 UX test bench"
status: active
owner: ux-testbench
issue: 13
date: 2026-12-22
---

# WP7.8: UX test bench

Issue [#13](https://github.com/EternalGoldenBraid/KineticComputing/issues/13). Developer panel and virtual avatar so the pose-to-force mapping is inspectable without a camera.

**Status: active.** First version committed (`devpanel.py`, `--pose-avatar`); not yet exercised with a keyboard or a real camera. Open: lead agreement to close, a live keyboard and camera pass.

## Progress

- 2026-12-22: sandbox layout fixed (cube in a viewport between the text strip and a key legend, left of the dev panel; before, the legend overlapped the cube and the panel clipped it). Big CALIBRATING banner with progress, TRACKING LOST banner, toasts for recalibrate / reset / new cue / calibrated, REACHED / TIMEOUT flash, time-left in the HUD. `Space` resets the sphere to the centre and restarts the trial on the same cue (physics untouched), `P` pauses, `R` new cue, `C` recalibrates.
- 2026-12-22: `--avatar-script "right:1.5-2.2,lost:4-4.6,recal@5.2,reset@8"` drives the avatar headless (holds: right left up down away toward lost; taps: reset recal cue; simulation seconds). The overlay view uses a synthetic gradient backdrop when there is no camera frame. Avatar key `X` (held) simulates lost tracking.
- 2026-12-22: mirror is now the CLI default (`--no-mirror` to disable); avatar arrow-right = sphere right in both modes; dev panel draws skeleton, neutral and wrist in the mapper's (mirrored) frame, with the raw wrist (grey dot) next to the filtered one (red ring).
- 2026-12-22: `--hand-live` (`interface/hand_input.py`): webcam, `MediaPipeHand`, `HandNormaliser(aspect=w/h)`, `PoseToForce(wrist=0)`, mirrored by default; `C` calls `normaliser.reset()` and `reanchor()`. Dev panel draws hand21 edges when the pose has 21 nodes. Tested with synthetic `HandFrame`s only (`tests/test_devpanel.py`); not run on a real camera.
- Evidence: headless PNGs of avatar, scripted replay and overlay inspected by eye; `tests/test_devpanel.py`. Not verified: real keyboard, real camera.
