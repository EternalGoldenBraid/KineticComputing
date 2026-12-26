---
parent: research/kinetic-interface
nav: "7.25 Camera calibration debug view"
status: proposed
owner: Helm (coordination); Cairn (geometry), Vernier (view and checks)
date: 2026-12-26
---

# WP7.25: Camera calibration debug view

Proposal from Nicklas, 2026-12-26: "I don't buy it that it's working." Fusion so far is a 2D similarity or homography between camera images (`fuse.py`, `fuse_online.py`). It has no camera geometry and was only verified on synthetic data and on frame rates. Nothing yet shows that two real cameras agree.

## Goal

A debug view that makes calibration and matching visible, with the cameras placed in a common scene by their extrinsics.

## Proposal

**View (standalone window, own files, numbers only, no camera frames saved or shown):**
- Scene: each camera drawn as a frustum at its estimated pose (R, t), the matched hand or body keypoints triangulated into 3D, and the rays from each camera to its observed points.
- Matching: the same keypoint as seen by each camera, side by side as normalised 2D points with residual lines to the reprojected position of the joint estimate; per-camera reprojection error (px or normalised) over time.
- Calibration state: online-mapping fit (residual, jumps), the current intrinsics guess and its source, the extrinsics with uncertainty, and a plain "agree / disagree" verdict.

**Geometry (Cairn):**
- Intrinsics: start from a field-of-view guess (or a checkerboard if wanted), refined later.
- Extrinsics: relative pose of two cameras from matched keypoints (essential matrix on hand and body points, scale from a known hand or bone length, or from MediaPipe's metric world landmarks).
- Reprojection error as the honesty metric, reported per camera and per node.

## Open questions

- Intrinsics: guess, checkerboard, or estimate from motion.
- Whether the extrinsics feed `fuse_joint` in place of the 2D mapping.
- Scale: from bone length or world landmarks.
