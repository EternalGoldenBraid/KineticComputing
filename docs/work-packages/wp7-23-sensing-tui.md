---
parent: research/kinetic-interface
nav: "7.23 Sensing TUI and live fusion view"
status: proposed
owner: Helm (coordination); Moss (app)
date: 2026-12-26
---

# WP7.23: Sensing TUI and live fusion view

Proposal from Nicklas, 2026-12-26. Nothing here is implemented.

## Goal

A separate terminal panel for the sensing side, like the AudioViz TUI, plus a live view of the jointly estimated pose graph with each camera's projection. The app's settings panel stays minimal.

## Proposal

**Process split.** The TUI is its own process. The app publishes a small telemetry stream; the TUI sends commands back through the existing `:` channel (`:cameras`, `:source`, `:blend`). Numbers only: camera frames are never sent or saved.

**Panel contents.**
- Per camera: fps, share of frames with a new detection (shows the IR strobe), confidence, frame mean as a darkness warning.
- Fusion: dominant camera and share per node over time; online-mapping state (fitting, converged, jump flag, residual); the camera time offset.
- Controls: camera multiselect, source (hand, pose, face), trust slider; a failed switch shows its error.

**Live fusion view.** The joint posterior (`fuse_joint.Posterior`) drawn as the pose graph in the common plane, with the covariance of each node as an ellipse and each camera's observed points (mapped into the plane) overlaid, so disagreement between cameras is visible. It lives in the app window, not in the TUI, because it needs the graphics.

## Reuse

AudioViz agent's advice: its TUI is Textual and part of the `audioviz` package, not a standalone library. Copy the small widgets (`device_checklist.py`, `devices.py`, `tile_list.py`, `keys.py`, `themes.py`) and keep Kinetic's panel standalone. It runs as a separate process linked to the engine by a socket (`deck_server.py`, `deck_client.py`); the wire format is unverified. Redraws should be throttled to the telemetry rate.

## Open questions

- Transport: socket or JSONL tail.
- Whether the fusion view also belongs in the TUI as a coarse text plot.
- Whether the telemetry should also go into the run log.
