---
parent: decisions/index
nav: "0003"
status: proposed
date: 2026-12-21
---

# 0003: Python 3.12, NumPy, SciPy, pytest, uv

**Status: proposed.**

## Decision

Python 3.12 pinned by `.python-version`, dependencies managed by uv, tests by pytest. PyTorch and Rust are deferred until differentiable inference or measured runtime needs appear.

## Rationale

Matches the research and learning focus; dense linear algebra is readable and fast enough for small graphs.
