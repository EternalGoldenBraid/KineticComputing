"""Shared Textual TUI building blocks for KineticComputing and AudioViz.

Provides project-agnostic primitives for live performance consoles:
- ``Control``: unified numeric slider, enum selector, boolean toggle, or action trigger.
- ``HalfBlockImage``: 2x vertical-resolution RGB image renderer using Unicode ``▀``.
- ``render_tabbed_controls``: AudioViz-style single-row tab strip + fader list.
- ``ManagedApp`` & ``ProcessLauncher``: non-blocking subprocess manager for TUI-first
  launching of companion visual windows while the TUI stays open as a control panel.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import subprocess
import sys
from typing import Any, Callable, Sequence

import numpy as np
from rich.color import Color
from rich.segment import Segment
from rich.style import Style
from rich.text import Text
from textual.widget import Widget


@dataclass(frozen=True)
class Control:
    """Single adjustable row in a tabbed TUI control panel (AudioViz-compatible)."""

    name: str
    category: str
    low: float
    high: float
    get: Callable[[Any], Any]
    set: Callable[[Any, Any], None]
    log: bool = False
    toggle: bool = False
    action: bool = False
    choices: Callable[[Any], tuple[Any, ...]] | tuple[Any, ...] | None = None
    step: float | None = None
    fmt: str | None = None
    description: str = ""

    def _choices(self, target: Any) -> tuple[Any, ...] | None:
        if callable(self.choices):
            return tuple(self.choices(target))
        return self.choices

    def position(self, target: Any) -> float:
        if self.action:
            return 0.0
        choices = self._choices(target)
        val = self.get(target)
        if choices:
            idx = choices.index(val) if val in choices else 0
            return idx / max(len(choices) - 1, 1)
        if self.toggle:
            return 1.0 if bool(val) else 0.0
        v = float(val)
        if self.log:
            lo = math.log10(max(self.low, 1e-6))
            hi = math.log10(max(self.high, 1e-6))
            vv = math.log10(max(v, max(self.low, 1e-6)))
            return min(max((vv - lo) / max(hi - lo, 1e-9), 0.0), 1.0)
        return min(max((v - self.low) / max(self.high - self.low, 1e-9), 0.0), 1.0)

    def nudge(self, target: Any, direction: int) -> None:
        if self.action:
            self.set(target, True)
            return
        step_dir = 1 if direction >= 0 else -1
        choices = self._choices(target)
        if choices:
            val = self.get(target)
            idx = choices.index(val) if val in choices else 0
            self.set(target, choices[(idx + step_dir) % len(choices)])
            return
        if self.toggle:
            cur = bool(self.get(target))
            self.set(target, not cur if direction == 0 else (direction > 0))
            return
        if self.step is not None:
            nv = float(self.get(target)) + step_dir * float(self.step)
            nv = min(max(nv, self.low), self.high)
            if self.step >= 1.0 and float(self.step).is_integer():
                self.set(target, int(round(nv)))
            else:
                self.set(target, round(nv, 4))
            return
        pos = min(max(self.position(target) + step_dir * 0.05, 0.0), 1.0)
        if self.log:
            lo = math.log10(max(self.low, 1e-6))
            hi = math.log10(max(self.high, 1e-6))
            self.set(target, round(10.0 ** (lo + pos * (hi - lo)), 2))
        else:
            self.set(target, round(self.low + pos * (self.high - self.low), 3))

    def format(self, target: Any) -> str:
        val = self.get(target)
        if self.action:
            return str(val) if val else "Enter"
        if self.toggle:
            return "on" if bool(val) else "off"
        if self._choices(target):
            return str(val)
        if self.fmt:
            return self.fmt.format(val)
        if isinstance(val, int):
            return str(val)
        f = float(val)
        if abs(f) >= 100:
            return f"{f:.0f}"
        if abs(f) >= 10:
            return f"{f:.1f}"
        return f"{f:.2f}"


_STYLE_CACHE: dict[tuple[int, int, int, int, int, int], Style] = {}


def _cached_halfblock_style(key: tuple[int, int, int, int, int, int]) -> Style:
    st = _STYLE_CACHE.get(key)
    if st is None:
        if len(_STYLE_CACHE) > 4096:
            _STYLE_CACHE.clear()
        st = Style(
            color=Color.from_rgb(key[0], key[1], key[2]),
            bgcolor=Color.from_rgb(key[3], key[4], key[5]),
        )
        _STYLE_CACHE[key] = st
    return st


class HalfBlockRenderable:
    """Fast Rich renderable for an ``(H, W, 3)`` uint8 RGB array using Unicode ``▀``."""

    def __init__(self, rgb: np.ndarray) -> None:
        self.rgb = rgb

    def __rich_console__(self, console, options):
        h, w, _ = self.rgb.shape
        rows = h // 2
        if rows == 0 or w == 0:
            return
        # Quantize slightly to 6-bit per channel for high cache hit rate + RLE spans
        q = (self.rgb[: rows * 2, :w] & 0xFC).tolist()
        nl = Segment.line()
        get_style = _cached_halfblock_style
        for r in range(rows):
            top = q[2 * r]
            bot = q[2 * r + 1]
            c = 0
            while c < w:
                t0, t1, t2 = top[c]
                b0, b1, b2 = bot[c]
                start = c
                c += 1
                while c < w and top[c] == top[start] and bot[c] == bot[start]:
                    c += 1
                yield Segment("▀" * (c - start), get_style((t0, t1, t2, b0, b1, b2)))
            yield nl


class HalfBlockImage(Widget):
    """Render an ``(H, W, 3)`` uint8 RGB array using ``▀`` half-blocks (2 pixels/cell)."""

    DEFAULT_CSS = "HalfBlockImage { width: 1fr; height: 1fr; }"

    def __init__(self, rgb: np.ndarray | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._rgb = rgb

    def set_image(self, rgb: np.ndarray) -> None:
        self._rgb = rgb
        self.refresh()

    def render(self) -> Text:
        if self._rgb is None or self._rgb.size == 0:
            return Text("")
        rgb = self._rgb
        h, w = rgb.shape[:2]
        out = Text()
        for y in range(0, h - 1, 2):
            top_row = rgb[y]
            bot_row = rgb[y + 1]
            for x in range(w):
                tr, tg, tb = int(top_row[x, 0]), int(top_row[x, 1]), int(top_row[x, 2])
                br, bg, bb = int(bot_row[x, 0]), int(bot_row[x, 1]), int(bot_row[x, 2])
                out.append(
                    "▀",
                    style=Style(
                        color=Color.from_rgb(tr, tg, tb),
                        bgcolor=Color.from_rgb(br, bg, bb),
                    ),
                )
            if y + 2 < h - 1:
                out.append("\n")
        return out


def render_tabbed_controls(
    tabs: Sequence[tuple[str, str]],
    tab_idx: int,
    rows: Sequence[Control],
    row_idx: int,
    target: Any,
    bar_w: int = 14,
) -> Text:
    """Render a single-row AudioViz-style tab bar, aligned fader list, and description."""
    out = Text()
    for i, (_, title) in enumerate(tabs):
        if i == tab_idx:
            out.append(f" {title} ", style="bold black on #f0b857")
        else:
            out.append(f" {title} ", style="dim")
        out.append(" ")
    out.append("\n\n")

    clamped_idx = min(row_idx, max(0, len(rows) - 1))
    for idx, c in enumerate(rows):
        sel = idx == clamped_idx
        marker = "▸ " if sel else "  "
        name_style = "bold #f0b857" if sel else "#c8d6d0"
        pos = c.position(target)
        filled = round(pos * bar_w)
        bar_str = "█" * filled + "─" * (bar_w - filled)
        val_str = c.format(target)
        out.append(marker, style="bold #f0b857" if sel else "dim")
        out.append(f"{c.name:<16}", style=name_style)
        out.append(f" {bar_str} ", style="#7cc4d9" if sel else "#4b6b75")
        out.append(f" {val_str}\n", style="bold white" if sel else "#d8e2dc")

    if rows:
        out.append("\n")
        out.append(rows[clamped_idx].description, style="italic #8fa3a8")
    return out


@dataclass(frozen=True)
class ManagedApp:
    """Descriptor for a companion GUI/visual app launched from the persistent TUI."""

    key: str
    label: str
    argv: tuple[str, ...]
    description: str = ""


class ProcessLauncher:
    """Spawn, poll, toggle, and cleanly stop companion visual apps from a TUI."""

    def __init__(self, apps: Sequence[ManagedApp]) -> None:
        self.apps: tuple[ManagedApp, ...] = tuple(apps)
        self._by_key: dict[str, ManagedApp] = {a.key: a for a in self.apps}
        self._procs: dict[str, subprocess.Popen[bytes]] = {}

    def is_running(self, key: str) -> bool:
        proc = self._procs.get(key)
        if proc is None:
            return False
        if proc.poll() is not None:
            self._procs.pop(key, None)
            return False
        return True

    def running_count(self) -> int:
        return sum(1 for k in list(self._procs) if self.is_running(k))

    def start(self, key: str, extra_args: Sequence[str] = ()) -> bool:
        if self.is_running(key):
            return True
        app = self._by_key.get(key)
        if app is None:
            return False
        cmd = [sys.executable, *app.argv, *extra_args]
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            return False
        self._procs[key] = proc
        return True

    def stop(self, key: str) -> None:
        proc = self._procs.pop(key, None)
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=1.5)
        except Exception:  # noqa: BLE001
            try:
                proc.kill()
            except Exception:  # noqa: BLE001
                pass

    def toggle(self, key: str, extra_args: Sequence[str] = ()) -> bool:
        if self.is_running(key):
            self.stop(key)
            return False
        return self.start(key, extra_args=extra_args)

    def stop_all(self) -> None:
        for key in list(self._procs):
            self.stop(key)
