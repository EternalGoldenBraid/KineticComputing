---
parent: research/index
nav: "Eurythmy"
status: proposal
date: 2026-12-21
---

# Exploration: speech eurythmy as paired audio and motion

**Status: proposal, exploratory.** Direction from Nicklas, via issue #1. No implementation is authorized; this page only frames the question. It is separate from WP2–WP4 and from [WP5](/research/multimodal-kinematic-inference).

## Question

Can a single synchronized video of speech eurythmy support exploratory cross-modal representation learning between speech and body movement, using extracted pose trajectories and speech features?

## Two claims to keep apart

- **Observed alignment.** Speech and movement are recorded together on one timeline. Measurable: timing relations, such as movement onsets against speech onsets or energy.
- **Hypothesized phoneme-level correspondence.** Specific movements correspond to specific phonemes. A hypothesis; one video cannot establish it, and any finding is a property of that performer and recording.

## Before anything is processed

1. **Permission.** Who owns the video, and do the performer and the rights holder permit this use and any publication of derived data? Unknown.
2. **Timing.** Are audio and video synchronized in the file, with what precision, and is the audio the speech the performer moves to? Unknown.
3. **Content.** Is the speech clear (single speaker, little music) and the full body visible?

Unverified: all three. A source video is not yet identified.

## Rough outline, if approved

Extract pose trajectories and speech features (e.g. onsets, energy, phone-level alignment if a transcript exists), then examine the alignment descriptively before any learned model. Pose from video is an estimate with its own error, which should be shown beside any result.

## Not decided

Any video, tool, model or evaluation. Raw video is not stored in this repo.
