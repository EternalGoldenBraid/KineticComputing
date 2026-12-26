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

### 7.24a status (Vernier, 2026-12-26): tooling built and tested on synthetic audio only

Module `src/kineticcomputing/interface/audio_sync.py` (numpy and scipy; tests `tests/test_audio_sync.py`). No real clap or microphone audio has been recorded yet.

- `detect_claps(Stream)`: onset stamps and strengths (high-pass, envelope, peak at least 8 times the background, onset at the 20 % point of the rise).
- `pair_offsets(a, b, onsets_a)`: per clap, cross-correlation (phase-transform weighted, sub-sample) of the audio around the onset; returns the offset of b's stamps against a's. Streams of different sample rate are resampled to the lower one.
- `fit_clock(pairs)`: `ClockMap(offset, rate, rms, n, span, rate_trusted)`; `to_ref(t)` converts a stream's stamps to the reference. With three claps a few seconds apart only the offset is identifiable (rate held at 0, `rate_trusted` False); the rate needs claps at least 10 s apart (start and end). One mismatched clap is dropped by leave-one-out.
- `video_claps(t, inter_hand_distance)` and `av_latency(video_t, audio_t)`: the frame where the hands meet and its lag behind the audio onset on the same device clock.
- `SyncSession(reference)`: the `:sync` backend. `add_audio(name, x, fs, t0)` per block, `status()` gives clap counts for the HUD, `ready()` after three claps in every stream, `finish()` returns `SyncResult` with `to_ref(cam, t)` and `offset_s(cam)`. Apply `to_ref` to a camera's frame stamps before `OnlineMapping.update` / `Delay`; the stamps must come from one host clock (for example `perf_counter` at capture), and the audio `t0` of each block is its capture stamp minus the block duration.
- Synthetic check (48 kHz, noise, two reflections, claps at 2 s and 30 s, true offset 137 ms and 50 ppm): offset within 0.3 ms, rate within 15 ppm; three claps give the offset within 0.3 ms; a 16 kHz stream and one mismatched clap are handled. These are synthetic numbers: real rooms add reverberation and clap shape differences.

Device check (names and formats only; nothing recorded): the laptop has three cameras and three capture devices. Integrated Camera (RGB and IR; video0 to video3) has no USB audio of its own: its microphone is the laptop array (card 0, sof-hda-dsp, analog and digital mic, 48 kHz stereo), a different clock domain from the camera. Logitech C930e: USB audio, card 1, 16 or 48 kHz 16-bit stereo. Trust Full HD Webcam: USB audio, card 2, 22.05 to 96 kHz, mono or stereo. With the Trust webcam streaming video through OpenCV, the three ALSA capture devices could each be opened (hardware parameters negotiated) at the same time, so video and microphone capture can run side by side. The C930e video device did not open through OpenCV by index (cause not found), so the C930e pair is untested for video. Consequence: the RGB and IR cameras share one microphone (the laptop array), so one clap fixes their relative audio clock but their video latencies are measured separately against it.

## 7.24b: Separation and localisation (later, optional)

Two microphones at a known spacing give a direction of arrival and a basic two-channel separation. Use an existing library (for example `pyroomacoustics`), not our own code; the result enters the joint estimate as one more observation factor. Expect modest separation quality with two cheap microphones. AudioViz has no source separation, so there is nothing to reuse.

## Open questions

- Whether the microphone streams are accessible alongside the video capture on these webcams.
- Whether 7.24b earns its place after 7.24a.
