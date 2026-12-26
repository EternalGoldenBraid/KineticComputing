"""On-canvas gesture panel (WP7.22): buttons, the saved gestures, a recording indicator and the last match.

Pure layout (`layout`, `hit`) so mouse access is testable without a window; `draw` paints it. Actions go through `CanvasMode.command`,
so keys, mouse and the `:gesture` commands share one path."""

from . import theme as T

BUTTONS = ("rec", "play", "match", "prev", "next")
LABELS = {"rec": "Rec x", "play": "Play z", "match": "Match m", "prev": "<", "next": "> l"}
MAX_ROWS = 6
W = 210


def layout(rect, n_items: int, row_h: int = 20):
    """{'panel', 'buttons': {name: Rect}, 'rows': [Rect]} anchored at the canvas's left edge, below the HUD line."""
    import pygame as pg

    x, y = rect.x + 8, rect.y + 34
    bw = [58, 58, 74, 24, 36]
    btn, bx = {}, x + 6
    for name, w in zip(BUTTONS, bw):
        btn[name] = pg.Rect(bx, y + 6, w - 4, 22)
        bx += w
    rows = [pg.Rect(x + 6, y + 36 + i * row_h, W - 12, row_h - 2) for i in range(min(n_items, MAX_ROWS))]
    bottom = y + 36 + max(len(rows), 1) * row_h + 48
    return {"panel": pg.Rect(x, y, W, bottom - y), "buttons": btn, "rows": rows}


def window(cvm):
    """Names shown: a sliding window of at most MAX_ROWS around the selection."""
    names = cvm.store.names
    lo = min(max(cvm.selected - MAX_ROWS + 1, 0), max(len(names) - MAX_ROWS, 0))
    return names, lo


def hit(rect, cvm, pos):
    """Maps a mouse position to ('button', name), ('row', index) or None."""
    names, lo = window(cvm)
    lay = layout(rect, len(names))
    for name, r in lay["buttons"].items():
        if r.collidepoint(pos):
            return "button", name
    for i, r in enumerate(lay["rows"]):
        if r.collidepoint(pos):
            return "row", lo + i
    return None


def press(cvm, what: str, now: float) -> str:
    """Runs a panel action and returns the feedback line."""
    if what == "rec":
        return cvm.command(["stop"], now) if cvm.rec is not None else cvm.command(["rec", cvm.next_name()], now)
    if what == "play":
        return cvm.command(["play", cvm.selected_name], now) if cvm.selected_name else "no gesture to play: record one first (x)"
    if what == "match":
        return cvm.command(["match", "off" if cvm.match_on else "on"], now)
    cvm.select(-1 if what == "prev" else 1)
    return f"selected {cvm.selected_name or 'none'}"


def draw(pg, surf, font, rect, cvm, now: float) -> None:
    names, lo = window(cvm)
    lay = layout(rect, len(names))
    pg.draw.rect(surf, T.PANEL, lay["panel"], border_radius=6)
    pg.draw.rect(surf, T.BARK, lay["panel"], 1, border_radius=6)
    for name, r in lay["buttons"].items():
        on = (name == "rec" and cvm.rec is not None) or (name == "match" and cvm.match_on) or (name == "play" and cvm.play is not None)
        col = T.CLAY if name == "rec" and on else T.ACCENT if on else T.FAINT
        pg.draw.rect(surf, col, r, 0 if on else 1, border_radius=4)
        label = "Stop x" if name == "rec" and on else LABELS[name]
        img = font.render(label, True, T.BG if on else T.TEXT)
        surf.blit(img, img.get_rect(center=r.center))
    for i, r in enumerate(lay["rows"]):
        k = lo + i
        if k == cvm.selected:
            pg.draw.rect(surf, T.BARK, r, border_radius=3)
        n = sum(1 for m, _, _ in cvm.store.items if m == names[k])
        surf.blit(font.render(T.fit(font, f"{names[k]}  x{n}", r.w - 8), True, T.TEXT if k == cvm.selected else T.DIM), (r.x + 4, r.y))
    if not names:
        surf.blit(font.render("no saved gestures", True, T.DIM), (lay["panel"].x + 10, lay["panel"].y + 40))
    y = lay["panel"].bottom - 42
    if cvm.rec is not None:
        if int(now * 2) % 2 == 0:
            pg.draw.circle(surf, T.CLAY, (lay["panel"].x + 14, y + 9), 6)
        secs = (cvm.rec[1][-1] - cvm.rec[1][0]) if len(cvm.rec[1]) > 1 else 0.0
        line = f"REC {cvm.rec[0]}  {secs:.1f} s"
        surf.blit(font.render(line, True, T.CLAY), (lay["panel"].x + 26, y))
    elif cvm.play is not None:
        surf.blit(font.render("PLAYING", True, T.ACCENT), (lay["panel"].x + 10, y))
    if cvm.matched and now - cvm.matched_t < 6:
        (n, d), *_ = cvm.matched
        surf.blit(font.render(T.fit(font, f"match: {n}  d {d:.2f}", W - 16), True, T.SAGE), (lay["panel"].x + 10, y + 18))
    elif cvm.match_on:
        surf.blit(font.render("match on: rest to score", True, T.DIM), (lay["panel"].x + 10, y + 18))
