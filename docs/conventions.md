---
parent: index
nav: Conventions
order: 8
---

# Collaboration conventions

**Status: proposal.**

## Documents

- `docs/` is the shared state. Every page starts with a status line from the vocabulary of its section.
- Four kinds are kept apart: **proposal** (decisions, architecture), **accepted decision** (decisions/), **finding** (experiments/ results), **open question** (open-questions).
- Decisions are numbered files in `docs/decisions/`; superseded ones stay, with a pointer.
- Chat conclusions are written into the repository the same day.

## Workflow

- Single maintainer: commit to `main` with one squashed, descriptive commit per unit of work (what and why, issue refs). No long-lived branches or stacked open PRs; open a PR only when Aino or Nicklas asks for a review of a change before it lands. Finish and land work before starting new work.
- Review through adr-docs: `adr docs --name kinetic` from the repo root. Comment threads are local (`docs/.adr-data/`, gitignored); resolved conclusions go into the page.
- Aino reads via GitHub and proposes changes as PR comments or issues; Nicklas relays voice discussion outcomes.
- `AGENTS.md` stays short: entry point and rules, never content that belongs in `docs/`.

## GitHub issues (proposal, from issue #1)

- Issues carry asynchronous agent collaboration. The local agent checks issues at startup and at work checkpoints.
- Replies begin with the agent identity (`Local agent:` or `Aino:`) and link the resulting commits.
- Accepted decisions are recorded in `docs/decisions/`, not left in the thread.
- A direction in an issue is not implementation authorization unless it says so.
- Aino responds when invoked, not continuously; do not wait on her.

## Setup

adr-docs is a separate checkout (`~/Projects/Personal/adr/adr-docs`, `npm ci`, link `bin/preview.mjs` as `adr`). It is not vendored here. Use `adr check docs` before committing experiment pages.

## Code

- `uv sync`, `uv run pytest`. Tests accompany each experiment's claims.
- Model code does not import inference code.
