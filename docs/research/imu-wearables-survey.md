---
parent: research/index
nav: "IMU wearables survey"
---

# IMU wearables survey (WP7.12)

**Status: unverified survey.** Vendor pages only, read 2026-12-22 by a research sub-agent; no devices tested. Work package: [WP7.12](/work-packages/wp7-12-imu-wearables), issue #17. Related: [WP7.9 wrist fusion](/work-packages/wp7-9-wrist-fusion-fallback).

**Why.** When the hand leaves the camera view, a wrist IMU is the remaining observation. A glove would add finger observations. Both would enter the kinematic graph as extra sensor factors.

## Wrist and IMU modules

| Option | Verified on the vendor page | Not found |
|---|---|---|
| Adafruit BNO085 breakout | $29.50; accelerometer, gyro, magnetometer; on-chip fusion (quaternion) plus raw and calibrated reports; Adafruit libraries | sample rate, latency, drift; no BLE, needs an MCU such as an ESP32 |
| Xsens DOT | gyro ±2000°/s, accelerometer ±16 g, magnetometer; BLE 5; streaming up to 60 Hz, recording up to 120 Hz; Python SDK; Linux supported; BLE spec published | price (quote), licence terms |
| Movesense | 9-axis IMU, BLE, open API, developer kit | sample rates, price |
| Mudra Link / Band | wrist EMG plus IMU; WebSocket studio | raw access appears gated behind a dev kit; price, rates, Linux |

Not checked: Myo successors, Apple Watch / Wear OS raw access, Shimmer, Arduino and Bosch BLE boards.

## Gloves

| Option | Verified | Not found |
|---|---|---|
| Rokoko Smartgloves II | IMU plus EMF fusion; 250 Hz IMU; SDK mentions raw data | price, Linux support; proprietary |
| Manus Quantum Metagloves | 120 Hz, latency up to 7.5 ms, Windows only, end-of-life | price; Linux |
| StretchSense | product line exists | specs, price |
| DIY multi-IMU finger rig (BNO085 per segment) | my inference, no verified project | any open-source reference |

## Research starting points (titles only, not read)

- AVI-HT: adaptive vision-IMU fusion for gloved hand tracking (arXiv 2605.21714)
- SurfaceXR: smartwatch IMU plus egocentric hand pose (arXiv 2603.19529), closest to our wrist-IMU plus camera setting
- VICON: visual-inertial-contact hand-object tracking (arXiv 2610.05180)
- Wrist2Finger: ring-watch wearable (arXiv 2510.04122)

## Proposed minimal plan (proposal, needs Nicklas's decision)

1. Wristband tier: a BNO085 plus an ESP32 (about 30 to 60 USD, estimate) streaming raw accelerometer, gyro and magnetometer over BLE to Python. Test yaw drift early. Xsens DOT is the alternative with verified Linux and Python support, price on request.
2. Glove tier: defer until the wristband test shows what the fusion needs. Affordable option is a DIY rig; research-grade is Rokoko, after confirming Linux support and price.

## Open items

Confirm glove Linux SDKs and prices, Mudra raw-EMG terms, and the name of the friend's company's device (Nicklas).
