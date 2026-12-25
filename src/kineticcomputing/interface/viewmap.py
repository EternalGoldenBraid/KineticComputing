"""One mapping from camera image to the plane, shared by the force input, the pointers, the drawn skeleton and the backdrop.

Image coordinates are the camera's own normalised (u, v), u right and v down, as the model reports them. `CameraMap.plane`
maps them to plane coordinates (x right, y up, the cube's z = 0 slice) and applies the mirror exactly once: with mirror on,
the plane is what a mirror would show, so a hand at the lower left of the displayed image is a node at the lower left of the plane.
The canvas (the plane view: box and hex lattice) has plane extent `extent` = (width, height). At scale 1 the image is
scaled to COVER the canvas (aspect preserved): the image edges along the tighter axis are the canvas edges, and the
other axis is cropped, so the cropped strip is not mapped and not reachable. The reachable range is therefore the whole
canvas. `scale` zooms, (`x`, `y`) shifts the image centre. `mode` is "absolute" (position in the image decides) or "relative"
(the legacy rest-origin mapping owned by the normaliser; this map is then not used for the force).
"""

from dataclasses import dataclass

import numpy as np

MODES = ("absolute", "relative")
STEPS = ("LEFT", "RIGHT", "TOP", "BOTTOM")


@dataclass
class CameraMap:
    aspect: float = 4 / 3  # image width / height
    mirror: bool = True
    extent: tuple = (2.0, 2.0)  # canvas size in plane units (set from the window each frame by the app)
    scale: float = 1.0
    x: float = 0.0
    y: float = 0.0
    mode: str = "absolute"

    @property
    def gain(self) -> float:
        """Plane units per image height."""
        return self.scale * self.cover

    @property
    def cover(self) -> float:
        """Plane units per image height at scale 1: the image just covers the canvas."""
        return max(self.extent[1], self.extent[0] / self.aspect)

    def visible(self) -> tuple[float, float, float, float]:
        """The part of the image on the canvas, (u0, v0, u1, v1); the rest is cropped."""
        c = self.image(np.array([[-self.extent[0] / 2, self.extent[1] / 2], [self.extent[0] / 2, -self.extent[1] / 2]]))
        (ua, va), (ub, vb) = c
        return min(ua, ub), va, max(ua, ub), vb

    def plane(self, img) -> np.ndarray:
        """(..., 2) normalised image coordinates to (..., 2) plane coordinates."""
        img = np.asarray(img, float)
        g = self.gain
        px = (img[..., 0] - 0.5) * self.aspect * g * (-1.0 if self.mirror else 1.0) + self.x
        py = -(img[..., 1] - 0.5) * g + self.y
        return np.stack([px, py], axis=-1)

    def image(self, plane) -> np.ndarray:
        """Inverse of `plane`: plane coordinates to normalised image coordinates."""
        plane = np.asarray(plane, float)
        g = self.gain
        u = 0.5 + (plane[..., 0] - self.x) / (g * self.aspect) * (-1.0 if self.mirror else 1.0)
        v = 0.5 - (plane[..., 1] - self.y) / g
        return np.stack([u, v], axis=-1)

    def screen_rect(self, cam) -> tuple[int, int, int, int]:
        """The whole image as (x, y, w, h) in pixels of a PlaneCamera: where the backdrop is drawn."""
        a, b = (cam.project([*self.plane(p), 0.0])[0] for p in ((0.0, 0.0), (1.0, 1.0)))
        x0, y0 = min(a[0], b[0]), min(a[1], b[1])
        return round(x0), round(y0), max(1, round(abs(b[0] - a[0]))), max(1, round(abs(b[1] - a[1])))

    def fit_extremes(self, pts) -> None:
        """Reach calibration: the bounding box of the image points the user held at their comfortable extremes becomes the plane box."""
        pts = np.asarray(pts, float)
        (u0, v0), (u1, v1) = pts.min(axis=0), pts.max(axis=0)
        hx, hy = max((u1 - u0) * self.aspect / 2.0, 1e-3), max((v1 - v0) / 2.0, 1e-3)
        g = min(self.extent[0] / 2.0 / hx, self.extent[1] / 2.0 / hy)  # the hand's bounding box fills the canvas
        self.scale = float(np.clip(g / self.cover, 0.3, 3.0))
        self.x = self.y = 0.0
        c = self.plane(np.array([(u0 + u1) / 2.0, (v0 + v1) / 2.0]))
        self.x, self.y = float(-c[0]), float(-c[1])


class ReachCal:
    """Reach calibration steps: hold the hand at the left, right, top and bottom comfortable extremes, one key press each."""

    def __init__(self):
        self.pts: list[np.ndarray] = []
        self.active = False

    def start(self) -> None:
        self.pts, self.active = [], True

    def cancel(self) -> None:
        self.pts, self.active = [], False

    @property
    def step(self) -> str:
        return STEPS[len(self.pts)]

    def record(self, img_xy, cmap: CameraMap) -> bool:
        """Store the current hand position; True once the fourth point is in and the map has been fitted."""
        self.pts.append(np.asarray(img_xy, float))
        if len(self.pts) < len(STEPS):
            return False
        cmap.fit_extremes(self.pts)
        self.cancel()
        return True


def synthetic_frame(size, marker=None):
    """A camera stand-in (BGR, no camera data): a gradient with a coarse grid, and a ring at `marker` (normalised image coordinates)."""
    import cv2

    w, h = size
    img = np.empty((h, w, 3), np.uint8)
    img[:] = (np.linspace(70, 40, w)[None, :, None] + np.linspace(0, 25, h)[:, None, None]).astype(np.uint8)
    for gx in range(0, w, max(w // 8, 1)):
        cv2.line(img, (gx, 0), (gx, h), (95, 90, 80), 1)
    for gy in range(0, h, max(h // 6, 1)):
        cv2.line(img, (0, gy), (w, gy), (95, 90, 80), 1)
    if marker is not None:
        c = (int(marker[0] * w), int(marker[1] * h))
        cv2.circle(img, c, max(h // 10, 6), (255, 255, 255), 3)
        cv2.drawMarker(img, c, (255, 255, 255), cv2.MARKER_CROSS, max(h // 5, 10), 2)
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), (200, 200, 200), 2)
    return img


def backdrop(pg, cmap: CameraMap, cam, img_bgr, dim: float = 0.55):
    """The camera image through the same map as the nodes: (surface, top-left px). Mirrored once, here."""
    import cv2

    x, y, w, h = cmap.screen_rect(cam)
    img = cv2.resize(img_bgr, (w, h), interpolation=cv2.INTER_AREA if w < img_bgr.shape[1] else cv2.INTER_LINEAR)
    if cmap.mirror:
        img = img[:, ::-1]
    rgb = np.ascontiguousarray((img[:, :, ::-1] * dim).astype(np.uint8))
    return pg.image.frombuffer(rgb.tobytes(), (w, h), "RGB"), (x, y)
