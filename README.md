# Kinetic Computing

Probabilistic inference over a kinematic graph, turning body movement into continuous control signals. Research project; see `docs/` (an [adr-docs](https://github.com/EternalGoldenBraid/adr-docs) site) and `AGENTS.md`.

```bash
uv sync && uv run pytest
adr docs --name kinetic     # review site, needs adr-docs installed separately
```

Sandbox quick start (`uv run kinetic-sandbox` with no arguments opens a start menu: j/k, Enter, h/l camera):

```bash
uv run --group camera kinetic-sandbox --preset hand     # webcam hand, overlay + graph, attract
uv run --group camera kinetic-sandbox --preset pose     # webcam upper body
uv run kinetic-sandbox --preset avatar                  # no camera, arrow keys; also --preset replay
```

`--camera` takes an index or a name substring (`--camera ir`). Explicit flags override a preset (`--preset hand --control push`). Panel values (gain, dead, full, mode, k, mirror) are
remembered in `data/sandbox_settings.json` (gitignored); `?` in the window lists the keys.
