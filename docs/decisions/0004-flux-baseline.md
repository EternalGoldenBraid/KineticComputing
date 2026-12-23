---
parent: decisions/index
nav: "0004"
status: accepted
date: 2026-12-23
---

# 0004: Whole-body flux control is the baseline of the kinetic interface

**Status: accepted.** Decided by Nicklas, 2026-12-23.

## Context

The kinetic interface ([WP7](/research/kinetic-interface)) first mapped one wrist to the sphere: push, then attract and repel ([7.3](/work-packages/wp7-3-pose-to-force)). Whole-body flux ([7.13](/work-packages/wp7-13-body-flux-force)) uses all tracked nodes: each visible node injects momentum, along its own filtered velocity, into a spatial substrate that decays, and the sphere flows in that field. Both were tried with the same sandbox, panel and avatar.

## Decision

- `--control flux` with the spatial substrate (WP7.13, stage 2) is the baseline control of the kinetic interface.
- The wrist-based modes (push, attract, repel) and their mapper are discarded. Their pages stay as finished work under [work packages](/work-packages), with their findings and run notes.
- Documentation describes the present state; past experiments and finished work live under the Done work packages.

## Consequences

- New work is measured against flux, not against the wrist mapper.
- [7.3](/work-packages/wp7-3-pose-to-force) and [7.7](/work-packages/wp7-7-adaptive-subgraph) are done. The 7.7 finding (node count did not change control timing) was measured through the wrist mapper; under flux the node set is an input, so it is not carried over.
- Proposals that assume the wrist mapper ([7.9](/work-packages/wp7-9-wrist-fusion-fallback), the push/attract stages of [7.11](/work-packages/wp7-11-pose-force-field)) need re-scoping before anyone starts them.

## Not decided

- Flux is hypothesis-level: it has not been verified with a real camera or a person, and no trial compares it with another control.
- Node weights (all equal today) and the node-to-cube scale and injection constant (`inject` 0.15) are unverified.
- Whole-body hypotheses [7.10](/work-packages/wp7-10-whole-body-conditioning), [7.11](/work-packages/wp7-11-pose-force-field) and [7.14](/work-packages/wp7-14-face-mode) remain proposals.
- Open questions: see [open questions](/open-questions).
