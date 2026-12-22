---
parent: decisions/index
nav: "0002"
status: proposed
date: 2026-12-21
---

# 0002: Factor graphs as the initial abstraction

**Status: proposed.**

## Decision

Models are expressed as factor graphs (variables plus factors with Gaussian parameters first). Inference algorithms take a graph and return beliefs; they do not define the model.

## Rationale

- Separates model from algorithm.
- Kalman filtering/smoothing are message passing on a chain, so equivalences become explicit.
- Extends to kinematic-graph structure and extra sensors by adding factors.

## Alternatives not chosen yet

Plain state-space matrices only (simpler, couples model to algorithm); full probabilistic-programming frameworks (heavy, less inspectable).

## Risks

Generic graph machinery can be over-built. Start with the chain LGSSM and grow only when an experiment needs it.
