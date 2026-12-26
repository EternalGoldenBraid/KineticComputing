"""Capture devices by name, a menu preview, and `--camera` as an index or a name substring.

Devices come from /dev/video* through VIDIOC_QUERYCAP (capture capability, full card name) and VIDIOC_ENUM_FMT
(grey-only formats are flagged IR); metadata nodes are skipped. The preview keeps the latest frame in memory for the
screen only: nothing is written to disk.
"""

import fcntl
import glob
import struct
from dataclasses import dataclass

QUERYCAP, ENUM_FMT = 0x80685600, 0xC0405602
CAP_VIDEO_CAPTURE, CAP_DEVICE_CAPS = 0x1, 0x80000000
GREY_FOURCC = {"GREY", "Y8  ", "Y10 ", "Y12 ", "Y16 ", "Y10B", "Z16 "}


@dataclass(frozen=True)
class Device:
    index: int
    name: str
    grey: bool  # grey-only formats: an IR camera

    @property
    def label(self) -> str:
        return f"{self.index} {self.name} ({'IR, grey' if self.grey else 'RGB'})"


def probe(path: str) -> Device | None:
    """Device for a capture node, None for anything else (metadata nodes, unreadable)."""
    try:
        with open(path, "rb", buffering=0) as fd:
            b = bytearray(104)
            fcntl.ioctl(fd, QUERYCAP, b)
            caps, dev_caps = struct.unpack_from("II", b, 84)
            if not (dev_caps if caps & CAP_DEVICE_CAPS else caps) & CAP_VIDEO_CAPTURE:
                return None
            fourcc = []
            for i in range(32):
                f = bytearray(64)
                struct.pack_into("II", f, 0, i, 1)
                try:
                    fcntl.ioctl(fd, ENUM_FMT, f)
                except OSError:
                    break
                fourcc.append(bytes(f[44:48]).decode("latin1"))
            card = bytes(b[16:48]).split(b"\0")[0].decode(errors="replace")
    except OSError:
        return None
    return Device(int(path[len("/dev/video"):]), card.split(":")[0].strip(), bool(fourcc) and all(c in GREY_FOURCC for c in fourcc))


def list_devices(paths=None, probe_fn=probe) -> list[Device]:
    paths = sorted(glob.glob("/dev/video[0-9]*"), key=lambda p: int(p[len("/dev/video"):])) if paths is None else paths
    return [d for d in (probe_fn(p) for p in paths) if d]


def resolve(spec, devices) -> int:
    """`--camera` value: an index, the kind `rgb` / `ir` (the first device of that kind), or a case-insensitive substring of one device label."""
    s = str(spec).strip()
    if s.isdigit():
        return int(s)
    if s.lower() in ("rgb", "ir"):
        hits = [d for d in devices if d.grey == (s.lower() == "ir")]
        if hits:
            return hits[0].index
    else:
        hits = [d for d in devices if s.lower() in d.label.lower()]
        if len(hits) == 1:
            return hits[0].index
    known = ", ".join(d.label for d in devices) or "none found"
    rgb, ir = next((d for d in devices if not d.grey), None), next((d for d in devices if d.grey), None)
    eg = f" Example: --camera {rgb.index},{ir.index}" if rgb and ir else ""
    raise SystemExit(f"--camera {s!r} matches {len(hits)} devices (known: {known}).{eg} (an index, rgb, ir, or a name matching one device)")


def open_capture(index: int):
    import cv2

    return cv2.VideoCapture(index)


class Preview:
    """Opens the highlighted device only while it is highlighted; `frame()` is an RGB uint8 array or None."""

    def __init__(self, open_fn=open_capture):
        self._open, self._cap, self.index, self.grey, self.error = open_fn, None, None, False, ""

    def show(self, device: Device | None) -> None:
        idx = None if device is None else device.index
        if idx == self.index:
            return
        self.close()
        self.index = idx
        if device is None:
            return
        self.grey, self.error = device.grey, ""
        try:
            cap = self._open(idx)
            if not cap.isOpened():
                raise OSError("cannot open")
            self._cap = cap
        except Exception as e:  # no cv2 (camera group missing), busy device, ...
            self.error = "no preview" if isinstance(e, ImportError) else f"cannot open: {e}"

    def frame(self):
        if self._cap is None:
            return None
        ok, bgr = self._cap.read()
        if not ok or bgr is None:
            return None
        if bgr.ndim == 2:
            return bgr[..., None].repeat(3, axis=2)
        rgb = bgr[..., ::-1]
        if self.grey:
            rgb = rgb[..., 1:2].repeat(3, axis=2)
        return rgb

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
        self._cap, self.index = None, None
