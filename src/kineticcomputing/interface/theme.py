"""The one place for colour: a forest palette (moss ground, bone text, one amber accent) plus the energy ramp and a fade helper.

Roles, not hues: draw code asks for TEXT, DIM, ACCENT ... and never writes an RGB literal. Text roles are checked against
BG/PANEL for WCAG contrast >= 4.5 in tests (`contrast`). BARK and FAINT are for lines and are not used for text.
"""

import numpy as np

Colour = tuple[int, int, int]

BG: Colour = (19, 26, 21)          # deep moss, not black
PANEL: Colour = (25, 34, 28)       # one step lighter: panels, rows
RAISED: Colour = (36, 48, 39)      # selected-row tint
TEXT: Colour = (226, 223, 205)     # bone
DIM: Colour = (146, 158, 138)      # lichen: descriptions, units, footers
ACCENT: Colour = (236, 170, 62)    # low sun amber: selection, focus, the one thing to look at
SAGE: Colour = (133, 170, 124)     # muted fern: secondary data (skeleton, ok)
MIST: Colour = (140, 188, 190)     # cool counterpoint for the sphere and measured velocity
BARK: Colour = (104, 80, 58)       # borders
FAINT: Colour = (52, 66, 55)       # grid and dimmed nodes
BERRY: Colour = (222, 98, 128)     # the cue: a cool berry red, apart from CLAY (errors), amber (predicted) and sage (coast)
CLAY: Colour = (214, 101, 84)      # errors and TRACKING LOST only
GOLD: Colour = (240, 221, 146)     # force arrow, top of the energy ramp
LILAC: Colour = (178, 156, 196)    # third slot / full-scale marker

TEAL: Colour = (104, 186, 176)     # pointer clusters
SAND: Colour = (205, 170, 120)
CLUSTERS: tuple[Colour, ...] = (ACCENT, TEAL, LILAC, SAND, MIST, GOLD)  # one per pointer cluster; apart from BERRY (cue), CLAY (errors)

SLOTS: tuple[Colour, ...] = (MIST, ACCENT, LILAC, SAGE)
TEXT_ROLES = {"TEXT": TEXT, "DIM": DIM, "ACCENT": ACCENT, "SAGE": SAGE, "MIST": MIST, "CLAY": CLAY, "BERRY": BERRY}

_STOPS = ((0.0, (24, 32, 26)), (0.35, (62, 88, 52)), (0.7, (128, 172, 96)), (1.0, GOLD))


def ramp(x: float) -> Colour:
    """Energy heatmap: forest floor -> moss -> fern -> pale gold; monotone in lightness, no rainbow."""
    x = float(np.clip(x, 0.0, 1.0))
    for (x0, c0), (x1, c1) in zip(_STOPS, _STOPS[1:]):
        if x <= x1:
            t = (x - x0) / (x1 - x0)
            return tuple(int(a + t * (b - a)) for a, b in zip(c0, c1))
    return _STOPS[-1][1]


def lerp(a: Colour, b: Colour, t: float) -> Colour:
    t = float(np.clip(t, 0.0, 1.0))
    return tuple(int(x + t * (y - x)) for x, y in zip(a, b))


def vis_colour(v: float) -> Colour:
    """Node visibility: clay-grey when unseen to fern when seen (clay here reads as 'weak', not as an error banner)."""
    return lerp((150, 110, 96), SAGE, v)


def _lum(c: Colour) -> float:
    k = [(x / 255) ** 2.2 if x / 255 > 0.04045 else x / 255 / 12.92 for x in c]
    return 0.2126 * k[0] + 0.7152 * k[1] + 0.0722 * k[2]


def contrast(a: Colour, b: Colour) -> float:
    la, lb = sorted((_lum(a), _lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


class Fade:
    """Eases a value toward a target so state colours and panels change calmly (no blinking)."""

    def __init__(self, rate: float = 6.0, value: float = 0.0):
        self.rate, self.value = rate, value

    def step(self, target: float, dt: float) -> float:
        self.value += (target - self.value) * (1.0 - np.exp(-self.rate * max(dt, 0.0)))
        return self.value


def fit(font, text: str, width: int) -> str:
    """Truncate `text` with an ellipsis so it never overflows `width` pixels."""
    if font.size(text)[0] <= width:
        return text
    while text and font.size(text + "…")[0] > width:
        text = text[:-1]
    return text.rstrip() + "…"


def backing(pg, surf, rect, alpha: int = 190) -> None:
    """Translucent moss plate under overlay text so it stays legible over a busy backdrop."""
    plate = pg.Surface(rect.size, pg.SRCALPHA)
    plate.fill((*BG, alpha))
    surf.blit(plate, rect.topleft)
