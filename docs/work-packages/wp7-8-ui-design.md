---
parent: work-packages/wp7-8-ux-testbench
nav: "7.8 UI design"
status: active
owner: ux-testbench
date: 2026-12-23
---

# WP7.8: UI design, forest theme

Nicklas found the interface "dirty". This page records the rules the redesign follows. Every colour comes from one module, `interface/theme.py`; drawing code asks for a role (TEXT, DIM, ACCENT ...) and never writes an RGB literal. All screenshots are rendered headlessly from synthetic data (virtual avatar, scripted keys); none contain camera frames.

## Palette

| Role | RGB | Use | Contrast on BG |
|---|---|---|---|
| BG moss | 19, 26, 21 | window ground (never pure black) | n/a |
| PANEL | 25, 34, 28 | panels, view tiles | n/a |
| RAISED | 36, 48, 39 | selected-row tint | n/a |
| TEXT bone | 226, 223, 205 | names, values | 14.2 |
| DIM lichen | 146, 158, 138 | descriptions, units, footer | 6.8 |
| ACCENT amber | 236, 170, 62 | selection, focus, the cue; the only warm colour | 9.4 |
| SAGE fern | 133, 170, 124 | skeleton, ok state | 7.3 |
| MIST | 140, 188, 190 | sphere, measured velocity | 9.2 |
| BARK | 104, 80, 58 | borders and rules (never text) | n/a |
| FAINT | 52, 66, 55 | grid, dimmed nodes (never text) | n/a |
| CLAY | 214, 101, 84 | errors and TRACKING LOST only | 5.3 |
| GOLD | 240, 221, 146 | force arrow, top of the energy ramp | n/a |

Energy heatmap ramp: forest floor (24, 32, 26), moss (62, 88, 52), fern (128, 172, 96), pale gold; lightness increases monotonically, so it survives greyscale and avoids rainbow. A test (`tests/test_theme.py`) checks text contrast >= 4.5 against BG and PANEL and the ramp's monotonicity.

## Hierarchy rules

- One title (KINETIC); section labels are small, uppercase, dim, with a bark rule running to the edge.
- Names are bone, descriptions dim; the selected row has an amber left bar and a raised tint, and its description turns bone. The highlight glides between rows (about 0.1 s), nothing blinks.
- Presets are grouped Camera, No camera, Subgraphs; columns sit on a grid (bar, name, description); long descriptions end in an ellipsis (`theme.fit`) instead of overflowing.
- Keys live in one quiet footer line; `?` shows the full key list in two columns, `:help <param>` the parameter meaning.
- HUD numbers are on a fixed grid: dim label, bone value, dim unit; the grid pitch is measured from the font so it holds at any window scale.
- State words are consistent: TRACKING, LOST, CALIBRATING; only LOST uses clay.
- Text drawn over the camera backdrop sits on a translucent moss plate.
- The parameter list scrolls to keep the selected row visible and shows the hint for it below.

## Screenshots (synthetic avatar, no camera)

![Start menu](/ui/menu.png)

![Main view, 1440 x 900](/ui/main-1440x900.png)

![Main view, 960 x 540](/ui/main-960x540.png)

![Tracking lost](/ui/lost-1440x900.png)

![Key help](/ui/help-1440x900.png)

## Limits

Judged by eye on these renders and by the contrast test only; not tried on a real display or by another user. The start menu is drawn on a fixed 960 x 720 canvas and scaled. The synthetic backdrop stands in for the camera image and is not part of the theme.
