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
- 2026-12-22: from Nicklas's live test (he ran `--pose-live` thinking it was hand): persistent `INPUT: POSE-LIVE / HAND-LIVE / AVATAR / REPLAY / ...` pill in viewer and panel with model, camera, mirror and fps; `G` graph view (`graphview.py`: full 33-node or 21-node skeleton in image space, visibility colours, nodes used by the mapper enlarged, raw vs filtered wrist, neutral and dead-zone box; mirrored like the force; works for hand, pose, avatar, replay); vim-style control panel (`controls.py`: `Tab` focus, `j/k` select, `h/l` and `H/L` fine/coarse, `:set gain 8`, `:recal`, `:mode`, `?` help) editing `PoseToForce` fields live (gain, dead, full, tau, smoother min_cutoff/beta, mirror, overlay, graph). `--camera N` selects the device. Headless PNGs of panel, help and graph (pose avatar, synthetic hand) inspected; `tests/test_controls.py`. Not verified: real keyboard (key repeat, dead-key `\``), real camera. Pose graph scale uses the 2-D shoulder width, so the neutral box is approximate for pose and exact for hand.
- 2026-12-22: WP7.11 stage 1 control modes (`controlmode.py`, `--control push|attract|repel`, `--k`, panel params `mode`/`k`, `:set mode attract`). Attract: the shaped wrist offset (dead zone to full) times `reach` 0.9 of the cube places a target and F = -k(r - target); repel flips the sign; push unchanged; no valid pose means zero force. The cube view draws a 5x5 arrow slice of the live control force at the sphere's depth plus a teal target marker; `PoseToForce` untouched. Headless PNGs inspected; tests in `tests/test_controls.py`. Not verified: feel with a real hand.
- 2026-12-22: launcher (`interface/launcher.py`): `--preset hand|pose|avatar|replay` (flags still override), a start menu when run with no arguments (j/k, Enter, h/l camera device), `kinetic-sandbox` console script, and last-used gain/dead/full/mode/k/mirror persisted in gitignored `data/sandbox_settings.json` (not written in `--headless`). The camera backdrop and wrist marker now follow the panel's mirror state. Tests in `tests/test_controls.py`; menu PNG inspected. Not verified: the menu and persistence on a real display.
- 2026-12-22: camera selection (`interface/cameras.py`): start menu lists capture devices by name via `VIDIOC_QUERYCAP`/`ENUM_FMT` (metadata nodes skipped, grey-only formats flagged IR, e.g. `0 Integrated Camera (RGB)`, `2 Integrated Camera (IR, grey)`), with a live thumbnail of the highlighted device (opened only while highlighted; screen only, never written to disk). `--camera` takes an index or a name substring (`rgb`, `ir`; ambiguous matches error). Tests use fake device lists and captures; menu layout checked with a synthetic gradient. Not verified: real preview frames.
- Evidence: headless PNGs of avatar, scripted replay and overlay inspected by eye; `tests/test_devpanel.py`. Not verified: real keyboard, real camera.
