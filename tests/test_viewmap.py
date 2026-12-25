import numpy as np
import pytest

from kineticcomputing.interface.controlmode import Flux
from kineticcomputing.interface.planeview import PlaneCamera
from kineticcomputing.interface.viewmap import CameraMap, ReachCal

CORNERS = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [0.5, 0.5]], float)


@pytest.mark.parametrize("mirror", [False, True])
def test_corners_and_centre_land_on_matching_plane_corners(mirror):
    cm = CameraMap(aspect=4 / 3, mirror=mirror)
    p = cm.plane(CORNERS)
    sx = -1.0 if mirror else 1.0
    assert np.allclose(p[4], 0)
    assert np.all(np.sign(p[:4, 0]) == sx * np.array([-1, 1, -1, 1]))  # left of the image = left of the displayed image
    assert np.all(np.sign(p[:4, 1]) == [1, 1, -1, -1])  # top of the image = top of the plane
    assert np.isclose(abs(p[1, 0]), cm.reach)
    assert np.allclose(cm.image(p), CORNERS)


def test_skeleton_pointer_and_backdrop_share_one_position():
    cm, cam = CameraMap(mirror=True, x=0.1, y=-0.05, scale=1.3), PlaneCamera((640, 480))
    xy = np.array([0.2, 0.7])
    node_px = cam.project([*cm.plane(xy), 0.0])[0]
    x, y, w, h = cm.screen_rect(cam)  # the backdrop rectangle, in which the mirrored image point must sit at the same pixel
    u = 1 - xy[0]
    assert np.allclose([x + u * w, y + xy[1] * h], node_px, atol=1.0)


def test_reach_calibration_maps_extremes_to_the_box():
    cm, cal = CameraMap(mirror=False), ReachCal()
    cal.start()
    ends = [(0.3, 0.5), (0.7, 0.5), (0.5, 0.3), (0.5, 0.8)]
    assert [cal.record(e, cm) for e in ends] == [False, False, False, True]
    assert not cal.active
    lo, hi = cm.plane((0.3, 0.8)), cm.plane((0.7, 0.3))
    assert np.allclose((lo + hi) / 2, 0, atol=1e-9)
    assert max(abs(hi - lo)) / 2 == pytest.approx(cm.reach)


def test_absolute_positions_leave_the_drive_velocity_unchanged():
    from kineticcomputing.interface.pose_control import PoseToForce

    def run(pos):
        fx, m = Flux(), PoseToForce()
        X = np.zeros((1, 33, 3))
        for i in range(4):
            X[0, :, 0] = 0.1 * i
            fx.observe(X, np.ones((1, 33)), 0.03 * i, False, pos=pos)
        return fx

    base, moved = run(None), run(np.full((1, 33, 2), 0.5))
    assert np.allclose(moved.nodes[..., :2], 0.5)
    assert np.allclose(moved.nodes[..., 2], base.nodes[..., 2])
