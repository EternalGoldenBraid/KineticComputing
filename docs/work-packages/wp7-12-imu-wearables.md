---
parent: research/kinetic-interface
nav: "7.12 IMU wearables"
status: proposed
owner: unassigned
issue: 17
date: 2026-12-22
---

# WP7.12: IMU wearables (wristband, glove)

Issue [#17](https://github.com/EternalGoldenBraid/KineticComputing/issues/17). Proposal from Nicklas, 2026-12-22.

**Goal.** Scope wrist and glove IMUs as extra observations for the kinematic graph. A wristband feeds [7.9](/work-packages/wp7-9-wrist-fusion-fallback); a glove adds finger observations.

**State.** Survey done, unverified: [IMU wearables survey](/research/imu-wearables-survey). No hardware bought.

**Next.** Nicklas picks a cheap raw-IMU wristband to test wrist-IMU fusion (candidate: BNO085 plus ESP32, or Xsens DOT). Glove tier follows.

**Observable.** Raw IMU stream rate and latency into Python; yaw drift over minutes; wrist position error when fused (via 7.9).
