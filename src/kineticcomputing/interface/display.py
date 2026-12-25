"""A resizable window with a logical canvas: every screen draws at a fixed logical height (720) and is scaled
uniformly to the window, so fonts, lines and layout scale together; extra width becomes extra scene width.

The canvas aspect follows the window within [MIN_ASPECT, MAX_ASPECT]; beyond that the canvas is letterboxed.
F11 toggles fullscreen; the window can be maximised and resized freely down to MIN_WINDOW.
"""

LOGICAL_H = 720
MIN_ASPECT, MAX_ASPECT = 1.25, 2.1
MIN_WINDOW = (640, 400)


def canvas_size(win, fixed=None) -> tuple[int, int]:
    if fixed:
        return fixed
    aspect = min(max(win[0] / max(win[1], 1), MIN_ASPECT), MAX_ASPECT)
    return round(LOGICAL_H * aspect), LOGICAL_H


class Display:
    def __init__(self, pg, window=(960, 720), fixed=None, title="Kinetic", resizable=True):
        self.pg, self.fixed, self.resizable, self.fullscreen = pg, fixed, resizable, False
        self.windowed = tuple(window)
        self.window = self._set_mode(self.windowed)
        pg.display.set_caption(title)
        self.canvas = pg.Surface(canvas_size(self.window.get_size(), fixed))

    def _set_mode(self, size):
        pg = self.pg
        flags = pg.RESIZABLE if self.resizable else 0
        if self.fullscreen:
            return pg.display.set_mode((0, 0), pg.FULLSCREEN)
        return pg.display.set_mode(size, flags)

    def _resized(self) -> None:
        self.window = self.pg.display.get_surface()
        size = canvas_size(self.window.get_size(), self.fixed)
        if size != self.canvas.get_size():
            self.canvas = self.pg.Surface(size)

    def toggle_fullscreen(self, on=None) -> None:
        self.fullscreen = (not self.fullscreen) if on is None else bool(on)
        self._set_mode(self.windowed)
        self._resized()

    def handle(self, e) -> bool:
        """True when the event was a window event that changed the canvas (callers refresh their size)."""
        pg = self.pg
        if e.type == pg.KEYDOWN and e.key == pg.K_F11:
            self.toggle_fullscreen()
            return True
        if e.type == pg.VIDEORESIZE and not self.fullscreen:
            w, h = max(e.w, MIN_WINDOW[0]), max(e.h, MIN_WINDOW[1])
            self.windowed = (w, h)
            if pg.display.get_surface().get_size() != (w, h):
                pg.display.set_mode((w, h), pg.RESIZABLE)
            self._resized()
            return True
        if e.type in (getattr(pg, "WINDOWSIZECHANGED", -1), getattr(pg, "WINDOWMAXIMIZED", -1), getattr(pg, "WINDOWRESTORED", -1)):
            if canvas_size(pg.display.get_surface().get_size(), self.fixed) != self.canvas.get_size():
                self._resized()
                return True
        return False

    def present(self) -> None:
        """Scale the canvas to the window, centred with a letterbox."""
        pg = self.pg
        win = pg.display.get_surface()
        ww, wh = win.get_size()
        cw, ch = self.canvas.get_size()
        s = min(ww / cw, wh / ch)
        size = (max(1, round(cw * s)), max(1, round(ch * s)))
        win.fill((0, 0, 0))
        img = self.canvas if size == (cw, ch) else pg.transform.smoothscale(self.canvas, size)
        win.blit(img, ((ww - size[0]) // 2, (wh - size[1]) // 2))
        pg.display.flip()
