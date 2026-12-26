# Kinetic Computing

Probabilistic inference over a kinematic graph, turning body movement into continuous control signals. Research project; see `docs/` (an [adr-docs](https://github.com/EternalGoldenBraid/adr-docs) site) and `AGENTS.md`.

```bash
uv sync && uv run pytest
adr docs --name kinetic     # review site, needs adr-docs installed separately
```

Kinetic quick start (`uv run kinetic` with no arguments opens a start menu: j/k source, m mode sphere/plane/canvas, h/l + Space cameras (up to two), Enter):

```bash
uv run --group camera kinetic --preset hand     # webcam hand, overlay + graph, flux
uv run --group camera kinetic --preset pose     # webcam upper body
uv run --group camera kinetic --preset face     # webcam face (needs data/models/face_landmarker.task); headless uses a synthetic nodding face
uv run kinetic --preset people                  # no camera: two virtual bodies, the second enters at 1.5 s and leaves at 5 s
uv run --group camera kinetic --preset hand --slots 4   # --slots S people (pose) or hands tracked at once, default 2; 1 = single
uv run kinetic --mode canvas --source hand --camera 0,2   # --mode sphere|plane|canvas, --source hand|pose|face, --camera a,b (two = joint fusion); live: `:mode canvas`, `:gesture rec NAME`, `:sync`, `--telemetry` + `kinetic-tui`, F fullscreen/clean
uv run kinetic --preset avatar                  # no camera, W/S lift both hands; also --preset replay
```

`--camera` takes an index or a name substring (`--camera ir`). Explicit flags override a preset (`--preset hand --no-mirror`). The force is flux (WP7.13): the motion of the whole skeleton drives a decaying field. Panel values (kappa, tau_s, sigma, diffuse, substrate, mirror) are
remembered in `data/kinetic_settings.json` (gitignored); `?` in the window lists the keys.
