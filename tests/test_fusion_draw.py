import numpy as np

from kineticcomputing.interface.fuse_joint import Camera, JointFuser
from kineticcomputing.interface.fusion_draw import ellipse_axes, fusion_primitives


def posterior():
    jf = JointFuser(3, {"rgb": Camera(sd=0.02), "ir": Camera(sd=0.08)})
    y = np.array([[0.0, 0.0], [0.5, 0.0], [0.5, 0.5]])
    p = jf.update(0.0, {"rgb": (y, None, np.array([True, True, False])), "ir": (y + 0.05, None, np.array([False, True, True]))})
    return y, p


def test_ellipse_axes_two_sigma_and_angle():
    rx, ry, ang = ellipse_axes(np.diag([0.04, 0.01]))
    assert np.allclose([rx, ry], [0.4, 0.2]) and abs(np.cos(ang)) > 0.999
    rx, ry, ang = ellipse_axes(np.diag([0.01, 0.04]))
    assert np.allclose([rx, ry], [0.4, 0.2]) and abs(np.sin(ang)) > 0.999


def test_primitives_cover_nodes_edges_points_and_dominant_tint():
    y, p = posterior()
    pr = fusion_primitives(p, {"rgb": (y, np.array([True, True, False])), "ir": (y + 0.05, np.array([False, True, True]))}, [(0, 1), (1, 2)])
    kinds = [q["kind"] for q in pr]
    assert kinds == sorted(kinds, key=["edge", "ellipse", "residual", "point", "node"].index)  # draw order
    assert kinds.count("node") == 3 and kinds.count("ellipse") == 3 and kinds.count("point") == 4 and kinds.count("edge") == 2
    nodes = {q["node"]: q for q in pr if q["kind"] == "node"}
    assert nodes[0]["dominant"] == "rgb" and nodes[2]["dominant"] == "ir" and nodes[1]["dominant"] == "rgb"
    assert nodes[0]["colour"] != nodes[2]["colour"]
    r = [q for q in pr if q["kind"] == "residual" and q["cam"] == "ir"][0]
    assert r["a"] != r["b"]


def test_nodes_not_ok_are_skipped():
    jf = JointFuser(2, {"rgb": Camera()})
    p = jf.update(0.0, {"rgb": (np.zeros((2, 2)), None, np.array([True, False]))})
    pr = fusion_primitives(p, None, [(0, 1)])
    assert [q["kind"] for q in pr] == ["ellipse", "node"] and pr[1]["node"] == 0
