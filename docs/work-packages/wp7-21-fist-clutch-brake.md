---
parent: research/kinetic-interface
nav: "7.21 Fist clutch and brake"
status: proposed
owner: Helm (coordination); Cairn (model), Moss (app)
issue: 27
date: 2026-12-24
---

# WP7.21: Fist clutch and brake

Issue [#27](https://github.com/EternalGoldenBraid/KineticComputing/issues/27). Proposal from Nicklas, 2026-12-24. Nothing here is implemented.

**Idea.** Two closed-fist gestures give the user control over engagement, like the pedals of a car.

```text
left fist   clutch   the pointer is disengaged: no gust (G = 0), the sphere coasts; the pointer may be repositioned freely
right fist  brake    extra damping while held: m r'' = G − ∇U − (γ + γ_brake) r'
```

The clutch lets the user move the hand back to the sphere without pushing it ([7.20](/work-packages/wp7-20-local-gust-effector)). The brake stops overshoot at a cell.

## Model

Status: implemented as a proposal, 2026-12-24 (Cairn). `src/kineticcomputing/interface/fist.py`, tests in `tests/test_fist.py` (synthetic landmarks only; no real hand data has been run). No cue anywhere.

- **Curl.** Per finger (index to little) `|tip - wrist| / |MCP - wrist|`, about 2 open and below 1 curled; mapped linearly between `r_open = 1.8` and `r_closed = 0.9` to [0, 1] and averaged (thumb ignored). Distances in one frame: scale free, no frames, 2D or 3D landmarks. The two ratio constants are hypotheses to check on real hands (Vernier's traces).
- **Hysteresis and debounce.** On above 0.7, off below 0.4, each held for `debounce = 0.08 s`. A hand not seen is not a fist. A test with noise around 0.7 shows at most 2 toggles where a plain threshold toggles many times.
- **Handedness convention** (the one of `hand.MediaPipeHand`): labels are MediaPipe's raw labels; `mirrored=True` means the image given to the model was a selfie mirror, so the raw label is the person's own hand; `False` means the unflipped camera image, so it is the opposite. `left` in `FistState` is the person's own left. The app mirrors by default, so it passes `mirrored=True` if it feeds the mirrored frame to the model, otherwise `False`; the only thing to check is which image the model saw.
- **Clutch.** `Ramp` moves the pointer gain to 0 while the left fist is held and back to 1 on release, linearly over `fade` (default 0.1 s), so force does not jump. **Brake.** The right fist fades `gamma_brake` (default 6.0, free parameter) in over `brake_fade` (0.05 s) as extra linear damping.
- **No-fist path.** With gains (1, 0) `ClutchBrake.force` returns `f + gust_f` with no extra operation: bit-identical (tested with `array_equal`, depth-0 wells).

```text
curl(lm) -> [0, 1];   person_hand(raw_label, mirrored) -> "Left" | "Right" | ""
FistTracker(on=0.7, off=0.4, debounce=0.08, mirrored=False).update(t, [(raw_label, lm), ...], mirrored=None) -> FistState(left, right)
ClutchBrake(fade=0.1, brake_fade=0.05, gamma_brake=6.0)
    .step(dt, fist_state) -> (pointer_gain, brake_gain)
    .force(f, v, gust_f, pointer_gain, brake_gain) -> force for Sphere.step   # f + pointer_gain gust_f - brake_gain gamma_brake v
```

Reproduce: `uv run pytest tests/test_fist.py`.

## Questions

- Fist detection: finger curl from the hand landmarks, with hysteresis and a short debounce, so tracking noise does not toggle it.
- Which hand is "left": the person's left or the mirrored image (the app mirrors by default)?
- Does the clutch fade the gust over a few frames, to avoid a jump in force?
- Hand-only input: the whole-body pose has no fist, so this applies to the hand preset.

## Work split

- **Cairn:** `fist.py` (curl score, hysteresis, left/right), `brake` damping in the sphere, clutch gating of the gust; tests on synthetic landmarks.
- **Moss:** show clutch and brake state in the HUD, panel rows `brake_damping`, log the state.
