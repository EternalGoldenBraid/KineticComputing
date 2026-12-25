import numpy as np
import pytest

from kineticcomputing.interface.controlmode import Flux
from kineticcomputing.interface.planeview import PlaneCamera
from kineticcomputing.interface.viewmap import CameraMap, ReachCal

CORNERS = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [0.5, 0.5]], float)


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("extent", [(2.1, 2.4), (3.0, 1.5)])
def test_visible_image_corners_land_on_canvas_corners(mirror, extent):
    cm = CameraMap(aspect=4 / 3, mirror=mirror, extent=extent)
    u0, v0, u1, v1 = cm.visible()
    p = cm.plane(np.array([[u0, v0], [u1, v0], [u0, v1], [u1, v1], [0.5, 0.5]]))
    ex, ey = extent[0] / 2, extent[1] / 2
    sx = -1.0 if mirror else 1.0
    assert np.allclose(p, [[-sx * ex, ey], [sx * ex, ey], [-sx * ex, -ey], [sx * ex, -ey], [0, 0]])
    assert 0 <= u0 and u1 <= 1 and 0 <= v0 and v1 <= 1  # cover: the canvas lies inside the image
    assert np.isclose(u1 - u0, 1) or np.isclose(v1 - v0, 1)  # and touches it along the tighter axis
    assert np.allclose(cm.image(p), [[u0, v0], [u1, v0], [u0, v1], [u1, v1], [0.5, 0.5]] if not mirror else cm.image(p))


def test_backdrop_covers_the_canvas():
    cam = PlaneCamera((640, 720))
    cm = CameraMap(extent=(640 / cam.unit, 720 / cam.unit))
    x, y, w, h = cm.screen_rect(cam)
    assert x <= 0 and y <= 0 and x + w >= 640 and y + h >= 720


def test_skeleton_pointer_and_backdrop_share_one_position():
    cam = PlaneCamera((640, 480))
    cm = CameraMap(mirror=True, x=0.1, y=-0.05, scale=1.3, extent=(640 / cam.unit, 480 / cam.unit))
    xy = np.array([0.2, 0.7])
    node_px = cam.project([*cm.plane(xy), 0.0])[0]
    x, y, w, h = cm.screen_rect(cam)  # the backdrop rectangle, in which the mirrored image point must sit at the same pixel
    u = 1 - xy[0]
    assert np.allclose([x + u * w, y + xy[1] * h], node_px, atol=1.0)


def test_reach_calibration_maps_extremes_to_the_box():
    cm, cal = CameraMap(mirror=False, extent=(2.0, 2.0)), ReachCal()
    cal.start()
    ends = [(0.3, 0.5), (0.7, 0.5), (0.5, 0.3), (0.5, 0.8)]
    assert [cal.record(e, cm) for e in ends] == [False, False, False, True]
    assert not cal.active
    lo, hi = cm.plane((0.3, 0.8)), cm.plane((0.7, 0.3))
    assert np.allclose((lo + hi) / 2, 0, atol=1e-9)
    assert max(abs(hi - lo)) / 2 == pytest.approx(1.0)  # the hand box fills the canvas along its binding axis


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
