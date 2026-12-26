---
parent: research/kinetic-interface
nav: "7.24 Clap sync and audio separation"
status: proposed
owner: Helm (coordination); Vernier (sync); Moss (app)
date: 2026-12-26
---

# WP7.24: Clap sync and audio source separation

Proposal from Nicklas, 2026-12-26. Nothing here is implemented.

## Goal

The webcams have microphones. Use them first to put all cameras on one clock, later to localise and separate sound sources.

## 7.24a: Clap sync (first)

A clap is a sharp audio impulse and a visible hand event.

- **Camera to camera:** cross-correlate the microphone tracks around each clap to get the offset between the devices' clocks. Sound travel adds about 3 ms per metre between cameras, small next to a 33 ms frame.
- **Audio to video, per camera:** the gap between the audio onset and the frame where the hands meet is that camera's audio/video latency.
- **Drift:** device clocks run at slightly different rates. Fit offset and rate from several claps, for example at the start and end, or three claps at start.
- **Output:** a per-camera time offset and rate that feed `Delay` in `fuse_online.py`, with a `:sync` command (clap three times).
- **Check:** synthetic audio with known offsets and drift, then a real clap test. Verify the offset stays consistent across claps, since the IR strobe may shift its timing.

## 7.24b: Separation and localisation (later, optional)

Two microphones at a known spacing give a direction of arrival and a basic two-channel separation. Use an existing library (for example `pyroomacoustics`), not our own code; the result enters the joint estimate as one more observation factor. Expect modest separation quality with two cheap microphones. AudioViz has no source separation, so there is nothing to reuse.

## Open questions

- Whether the microphone streams are accessible alongside the video capture on these webcams.
- Whether 7.24b earns its place after 7.24a.
