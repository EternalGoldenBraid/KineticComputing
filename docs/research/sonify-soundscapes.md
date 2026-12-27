---
nav: "Sonify scenes and soundscapes"
date: 2026-12-27
parent: research/asana-sound-vocabulary
status: proposal
---

# Sonify scenes and soundscapes

**Status: implemented, not yet auditioned.** Reader: someone who plays with the sonification (`sonify` TUI or Sonify Visual) and wants to know what a scene is and how to add one.

## What a scene is

A scene is one named preset applied in one step by `SonifyController.apply_scene` (`src/kineticcomputing/sonify/app.py`). It sets: voice timbre, tuning and root pitch, the reverb (space, mix, decay), the diffusion parameters (diffusivity, decay, gravity β) and the pitch mapping (frequency range, height anchor, span, gravity bias). Select it with `F1`..`F6`, the `scene` control on the deck tab, or `--scene NAME`. The TUI and Sonify Visual share the scene through the sync state, including the reverb space.

| Key | Scene | Character (hypothesis) |
|---|---|---|
| F1 | `yoga-flow` | pentatonic, mid reverb |
| F2 | `stillness-cascade` | low harmonic series, long tail |
| F3 | `ecstatic-dance` | wide range, short tail |
| F4 | `hand-harp` | `hand21` graph, plucked register |
| F5 | `raw-physics` | sine, continuous pitch |
| F6 | `temple-cave` | stone meditation hall (new) |

## `temple-cave`: the acoustic

Request (review comment on [Phase 2 diffusion](/research/sonify-phase2-diffusion)): a Buddhist monk cave or meditation temple soundscape.

Design, all **hypotheses until someone listens**:

- **Space.** A new `reverb_space = "cave"` (`REVERB_SPACES` in `synth.py`) swaps the four short feedback lines (53 to 151 ms) for six long, mutually non-harmonic ones (97 to 463 ms). With decay 0.8 and mix 0.7 the measured tail is more than twice the `room` default's; see `test_temple_cave_scene_uses_a_longer_reverb_tail_and_syncs`.
- **Register.** Root 65.4 Hz, range 65 to 523 Hz, harmonic-series tuning, `cello-modal` timbre: a low, drone-like body with bowl-like partials.
- **Stillness.** Low diffusivity (0.2) and slow decay (0.2): energy lingers and spreads slowly, so a held pose keeps a slowly evolving hum.

Limits: the reverb is a simple feedback-delay network without damping, so the tail will sound metallic rather than stone-like; a lowpass in the loop and early reflections are the obvious next steps. Nothing here uses recorded impulse responses or samples.

## Adding a scene

1. Add the name to `DJ_SCENES` and a preset dict in `apply_scene` (optional `reverb_space`, `graph`).
2. Bind a key in `sonify/tui.py` (`BINDINGS`) and `scene_keys` in `app.py`.
3. Extend the sync test in `tests/test_sonify_tui.py` if the scene sets a new state field.

## Open questions

1. Damped feedback lines, early reflections, or a measured impulse response (see [learned pose voice](/research/sonify-learned-pose-voice) for licensing of audio assets)?
2. A continuous background bed (a drone that exists without motion) contradicts "stillness = silence"; it would need its own decision.
3. Whether the wiring Plumb is adding touches the scene list; this page should then be merged with it.
