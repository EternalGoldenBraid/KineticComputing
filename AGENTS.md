# AGENTS.md

Entry point for any agent joining Kinetic Computing. Keep this short; content lives in `docs/`.

**Project.** Research software: body movement to continuous control signals via probabilistic inference over a kinematic graph. Owner: Nicklas. Aino (ChatGPT) is research/architecture collaborator via GitHub.

**Read first.** `docs/vision.md`, `docs/architecture.md`, `docs/decisions/`, `docs/work-packages.md`, `docs/conventions.md`.

**Rules.**
- Model is decoupled from inference; sensing, inference and effectors are separate.
- Do not commit to one inference algorithm or build a full tracker yet.
- Mark things as proposal / accepted decision / finding / open question. Never promote a proposal yourself.
- Record substantive decisions in `docs/decisions/` the same day.
- Prefer clarity and inspectability over speed.

**Commands.** `uv sync`; `uv run pytest`; review site: `adr docs --name kinetic` (adr-docs is a separate checkout at `~/Projects/Personal/adr/adr-docs`, not vendored).

**Layout.** `src/kineticcomputing/` code · `docs/` adr-docs site · `docs/public/graph/` DocGraph JSON · `src/kineticcomputing/interface/` kinetic-interface sandbox (WP7).
