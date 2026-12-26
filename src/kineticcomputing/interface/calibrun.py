"""`:calib` in the app (WP7.25): a guided paired RGB + IR hand recording, then the per-node agreement check, no agent needed.

The app feeds each frame's 21 landmarks per camera (`feed_hands`, the same hook `:sync` uses); the run walks the protocol of
`fuse_bench` (five calibration holds, still, move), shows the instruction and a countdown in `status()`, and at the end
`finish()` runs `calib_check` on the landmarks held in memory. Landmarks only: no frame is ever passed in. The landmark file
(`fuse-bench-v1`, re-analysable with `python -m kineticcomputing.interface.calib_check`) is written when `save_to` is given.
"""

import json
import threading
from pathlib import Path

import numpy as np

from .calib_check import check_rows, report
from .fuse_bench import FORMAT, PROTOCOL

LEAD = 2.0  # s of "get ready" before each phase; frames in it are dropped


class CalibRun:
    """`cams`: objects with .tag and .grey (first non-grey = RGB, first grey = IR); `sizes[tag] = (w, h)` px of the stream, default 640x480."""

    def __init__(self, cams, now: float, sizes: dict | None = None, save_to: str | None = None, protocol=PROTOCOL):
        grey = [c for c in cams if c.grey]
        colour = [c for c in cams if not c.grey]
        if not grey or not colour:
            raise ValueError("calibration needs one RGB and one IR camera")
        self.role = {colour[0].tag: "rgb", grey[0].tag: "ir"}
        self.sizes = {r: (sizes or {}).get(t, (640, 480)) for t, r in self.role.items()}
        self.protocol, self.save_to, self.t_start = tuple(protocol), save_to, now
        self.rows: list[dict] = []
        self.result: dict | None = None
        self._lock = threading.Lock()
        self.ends, t = [], now
        for _, dur, _ in self.protocol:
            t += LEAD + dur
            self.ends.append(t)

    def phase(self, now: float):
        """(index, name, seconds until the hold starts or None while it runs, seconds left) or None when the protocol is over."""
        for i, end in enumerate(self.ends):
            if now < end:
                name, dur, _ = self.protocol[i]
                start = end - dur
                return i, name, (start - now if now < start else None), end - now
        return None

    def feed_hands(self, tag, t, hands_img, now: float | None = None, score: float = 1.0):
        """One camera frame at app time `t` (the clock of the run's start; `now` defaults to it); `hands_img` is a list of (21, 2) landmark arrays."""
        role, ph = self.role.get(tag), self.phase(t if now is None else now)
        if role is None or ph is None or ph[2] is not None:
            return
        hand = next((np.asarray(h, float) for h in hands_img if h is not None), None)
        with self._lock:
            self.rows.append({"cam": role, "phase": ph[1], "t": float(t), "wrist": None if hand is None else hand[0].tolist(),
                              "img21": None if hand is None else np.round(hand, 5).tolist(), "score": None if hand is None else score})

    def done(self, now: float) -> bool:
        return self.phase(now) is None

    def status(self, now: float) -> str:
        ph = self.phase(now)
        if ph is None:
            return "calibration: finishing"
        i, name, wait, left = ph
        msg = self.protocol[i][2]
        got = {r: sum(1 for x in self.rows if x["cam"] == r and x["phase"] == name and x["wrist"] is not None) for r in ("rgb", "ir")}
        head = f"calibration {i + 1}/{len(self.protocol)}"
        return f"{head}: get ready, {msg} in {wait:.0f} s" if wait is not None else f"{head}: {msg}  {left:.0f} s  hands seen rgb {got['rgb']} ir {got['ir']}"

    def finish(self) -> str:
        with self._lock:
            rows = list(self.rows)
        head = {"format": FORMAT, "cameras": {r: {"width_px": float(w), "height_px": float(h)} for r, (w, h) in self.sizes.items()}, "protocol": [p[:2] for p in self.protocol], "clock": "app"}
        if self.save_to:
            Path(self.save_to).parent.mkdir(parents=True, exist_ok=True)
            Path(self.save_to).write_text(json.dumps(head) + "\n" + "".join(json.dumps(r) + "\n" for r in rows))
        try:
            self.result = check_rows(head, rows)
        except SystemExit as e:  # too few paired hands: say so instead of a report
            self.result = {"error": str(e)}
            return f"calibration failed: {e}"
        self.result.pop("header", None)
        v = self.result.get("verdict")
        st = self.result["maps"][self.result["best_map"]]["still"]
        return f"calibration done: {'AGREE' if v['agree'] else 'DISAGREE'}, median node residual {st['median_px']:.1f} px = {st['median_palm_frac']:.0%} of the palm ({self.result['best_map']})" if v else "calibration done: no verdict"

    def full_report(self) -> str:
        return report(self.result) if self.result and "error" not in self.result else ""
