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

## Questions

- Fist detection: finger curl from the hand landmarks, with hysteresis and a short debounce, so tracking noise does not toggle it.
- Which hand is "left": the person's left or the mirrored image (the app mirrors by default)?
- Does the clutch fade the gust over a few frames, to avoid a jump in force?
- Hand-only input: the whole-body pose has no fist, so this applies to the hand preset.

## Work split

- **Cairn:** `fist.py` (curl score, hysteresis, left/right), `brake` damping in the sphere, clutch gating of the gust; tests on synthetic landmarks.
- **Moss:** show clutch and brake state in the HUD, panel rows `brake_damping`, log the state.
