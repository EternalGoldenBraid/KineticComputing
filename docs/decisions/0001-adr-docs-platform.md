---
parent: decisions/index
nav: "0001"
status: proposed
date: 2026-12-21
---

# 0001: adr-docs as review interface

**Status: proposed.**

## Decision

`docs/` is an adr-docs site. adr-docs stays a separate checkout, not vendored or copied.

## Rationale

Comment threads, graphs and experiment pages are already provided; duplicating them costs maintenance and hides upstream fixes.

## Consequences

- Preview with `adr docs --name kinetic` (adr-docs must be installed locally; see [conventions](/conventions)).
- Comment data (`docs/.adr-data/`) is gitignored; conclusions from threads must be written back into the pages.
