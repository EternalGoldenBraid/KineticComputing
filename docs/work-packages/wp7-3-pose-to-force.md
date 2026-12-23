---
parent: research/kinetic-interface
nav: "7.3 Pose to force"
status: done
owner: kinetic-dev
issue: 7
date: 2026-12-22
---

# WP7.3: Pose-to-force baseline

Issue [#7](https://github.com/EternalGoldenBraid/KineticComputing/issues/7). Calibrated wrist offset, dead zone, saturation, smoothing; camera-overlay view.

**Status: done, superseded by flux.** Decided by Nicklas, 2026-12-23: the whole-body flux control ([7.13](/work-packages/wp7-13-body-flux-force), [decision 0004](/decisions/0004-flux-baseline)) is the baseline; this wrist mapper and the push, attract and repel modes built on it are discarded. Kept as history: findings and how-to-run notes below. Verified on a scripted motion only; no human trial, live x sign unchecked, no end-to-end latency.

## Findings and how to run (history)

Deliberately simple, no learning. The right wrist, relative to a neutral position calibrated from the first 20 valid frames (hold still), gives a force per axis: zero inside a dead zone of 0.25 shoulder widths, then linear to saturation at 1.0 shoulder width, smoothed with a 0.08 s time constant. Missing pose lets the force decay to zero; nothing is extrapolated. Hand up gives +y, image-right gives +x, toward the camera gives +z (the sandbox mirrors x by default, like a mirror view; `--no-mirror` turns it off; `PoseToForce` itself defaults to unmirrored).

- Code: `pose_control.py` (mapper, replay and live inputs, scripted test motion), wired into the sandbox: `--pose-live` (webcam), `--pose-replay scripted|<log>`.
- Verification: a scripted motion (rest, hand up, hand right, hand toward the camera, each held 1 s and returned) is replayed through the mapper into the sphere. Each segment must move the sphere along the matching axis by at least 0.15 cube units with the other axes below 20 % of that. 3 tests, including dead-zone rest and decay on missing pose.
- Headless: `uv run python -m kineticcomputing.interface.sandbox --headless --pose-replay scripted --seconds 10`.

![Scripted hand-up segment](/kinetic-interface/pose-scripted-up.png)

Force arrow (red) points up while the scripted hand is raised, and the sphere rises.

### Camera overlay view

With `--pose-live` the window opens in an overlay view (`V` toggles to the free 3D view): the dimmed camera image is the plane z = 0 of the volume, the sphere, target and cube are drawn by a pinhole at the physical camera (`OverlayCamera`), so x/y line up with the image, and z toward the camera makes things larger. A red ring marks the tracked wrist. The image is flipped (mirror is the default) so the picture and the force agree. Camera pixels stay in memory only and are never saved or logged. Checked headless with a synthetic backdrop (not a real camera frame).

### Limits

- The overlay depth scale (camera 3 units from the plane, cube half-side = 42 % of window height) is an arbitrary choice, not calibrated to the real camera.
- The scripted motion is synthetic, so it tests the mapping, not the estimator or a person. It does not test the sign of x on a live camera; that needs a person (`--no-mirror` exists for that reason).
- No real video of a defined motion has been used yet. A bounded Wikimedia Commons search found no clearly suitable clip (hits were push-up and sign-language videos, which do not map cleanly onto three axes).
- No latency, stability or target-acquisition measurements with a human yet, which are the observables for this experiment.
- Sphere has no spring: it stops when the force is zero, it does not return.
