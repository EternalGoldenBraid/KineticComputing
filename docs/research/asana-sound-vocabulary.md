---
nav: "Asana vocabulary"
date: 2026-12-27
parent: research/index
status: proposal
---

# Inquiry: yoga asana vocabulary, transitions, and sound mapping

**Status: proposal, exploratory.** Sidequest from Nicklas. No implementation is authorized yet; this page frames the vocabulary, transition structure, sound mapping, and open questions.

## Question

Can we tokenize yoga asanas and their transitions into a structured kinematic vocabulary, associate a sound with each token (and optionally each transition), and play those sounds live by moving into poses in front of the camera?

## What exists in this repo today

- **No asana catalogue yet.** Nothing in this repo currently defines yoga poses, pose templates, or asana transition graphs.
- **Sensing & 3D pose graph ready.** `mp_pose33` (`graph.py`, `pose.py`) is already wired into single-camera and multi-camera `UnifiedStream` / `MultiFuser3D`, and `sounddevice` is already in the Python environment.
- **Architecture boundary.** Pose estimation (sensing), pose/transition inference (state + token posterior), and sound generation (effector) stay separate per `AGENTS.md`.

## Where an asana + transition catalogue could come from

Three options (not mutually exclusive):

1. **Canonical vinyasa loop first (smallest, cleanest transition graph).**
   - **Surya Namaskar A (Sun Salutation A):** ~8–10 distinct poses in a closed directed graph (e.g. `tadasana` → `urdhva_hastasana` → `uttanasana` → `ardha_uttanasana` → `phalakasana` → `chaturanga` → `urdhva_mukha_svanasana` → `adho_mukha_svanasana` → back to `tadasana`).
   - **Ashtanga Primary Series** or a standing-pose subset (`virabhadrasana` I/II/III, `trikonasana`, `vrksasana`, `utkatasana`) extends naturally once the loop works.
   - Advantage: real biomechanical transitions are explicit edges, not just an unordered list of static labels.
2. **External public taxonomies (for naming / hierarchy, not ready-made 3D transitions).**
   - **Yoga-82** (82 asanas in a 3-level hierarchy: 6 → 20 → 82 classes) gives a well-known pose vocabulary, though it is an image dataset without canonical 3D joint templates or a transition graph (license/availability to verify before use).
3. **Personal template capture (ground truth for your own body and camera).**
   - Record a short hold (1–2 s) per pose through our own `mp_pose33` pipeline and store view-invariant joint-angle / body-relative templates (landmarks only, no video). Avoids proportion and camera-angle mismatch immediately.

## Tokenization: two layers to keep apart

- **Pose tokens (nodes):** Each asana is a prototype in a view-invariant space (joint angles + limb orientations relative to gravity/torso from `mp_pose33`). Inference outputs a posterior over tokens (plus an `other / in-transition` state) with dwell/hysteresis so tracker jitter never double-triggers a sound.
- **Transition tokens (directed edges):** Valid transitions `(asana_a → asana_b)` form a directed graph. Moving between two poses can be tracked as a continuous progress variable `u ∈ [0, 1]` and speed, which also acts as a **prior** for pose recognition (knowing you are in `phalakasana` makes `chaturanga` or `adho_mukha` far more likely than `vrksasana`).

## Sound mapping (effector)

- **Discrete on pose entry / hold:** Each pose token triggers a distinct voice — e.g. a note or chord on a pentatonic/modal scale, a synthesized singing-bowl/pad, a user-supplied WAV sample, or a MIDI note out to a synth/DAW. Playing a Sun Salutation literally plays a musical phrase.
- **Continuous along transitions:** Transition progress `u` and movement velocity modulate timbre, filter cutoff, harmonic crossfade, or swell between the source and target pose sounds.

## Smallest first prototype (proposal)

1. Define an 8-pose **Surya Namaskar A** vocabulary + directed transition graph in a small JSON/YAML spec.
2. Record (or seed analytically) `mp_pose33` joint-angle templates for those 8 poses.
3. Map each token to a distinct synthesized tone/chord via `sounddevice` (zero external assets required) with hysteresis on entry and gentle release on exit.
4. Run live from one webcam (or calibrated multi-camera 3D `mp_pose33`) and inspect token confidence + active transition on screen while playing.

## Open questions

1. **Starting vocabulary:** Start with a tight 8–10 pose vinyasa loop (e.g. Surya Namaskar A + standing poses), or import a broader 82-pose taxonomy up front?
2. **Templates:** Record your own 1–2 s holds via `mp_pose33`, or start from hand-crafted / synthetic 3D angle prototypes?
3. **Sound engine:** Built-in real-time synthesis (`sounddevice`: tones/chords/pads), WAV samples per pose, or MIDI output to an external synth/DAW?
4. **Trigger style:** Discrete sound on entering/holding a pose, continuous morphing across transitions, or both?
5. **Camera setup:** Single webcam `mp_pose33` first (fastest to test standing back from the laptop), or calibrated two-camera 3D `mp_pose33`?
