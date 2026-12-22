"""Control modes for the pose-driven sandbox (WP7.11 stage 1): how the hand turns into a force on the sphere.

push    F = u, the mapper's force (offset from neutral pushes the sphere). The default, unchanged.
attract the hand offset places a target in the cube and F = -k (r - target) (the WellField form, centre = target).
repel   the same with the sign flipped: F = +k (r - target).
The target is the wrist offset from the calibrated neutral, shaped like the mapper (dead zone to `full`) and scaled to
`reach` of the cube half-side, so the hand at rest puts the target at the centre. Reads the mapper, never changes it.
No valid pose (missing or calibrating) means no force.
"""

from dataclasses import dataclass

import numpy as np

MODES = ("push", "attract", "repel")


@dataclass
class Control:
    mode: str = "push"
    k: float = 4.0  # stiffness of the target well
    reach: float = 0.9  # cube half-side reached at full hand deflection

    def target(self, m) -> np.ndarray | None:
        if m.wrist_xyz is None or m.neutral is None:
            return None
        d = m.wrist_xyz - m.neutral
        shaped = np.sign(d) * np.clip((np.abs(d) - m.dead) / (m.full - m.dead), 0.0, 1.0)
        return self.reach * shaped

    def apply(self, u, r, m, ok: bool = True) -> tuple[np.ndarray, np.ndarray | None]:
        """Force on the sphere at r and the hand target (None in push mode or without a valid pose)."""
        if self.mode == "push":
            return u, None
        tgt = self.target(m) if ok else None
        if tgt is None:
            return np.zeros(3), None
        sign = -1.0 if self.mode == "attract" else 1.0
        return sign * self.k * (np.asarray(r, float) - tgt), tgt
