import numpy as np
import pytest

from kineticcomputing.interface.graph import HAND21, MP_POSE33, POSE_SUBGRAPHS, Subgraph, SubgraphSelector
from kineticcomputing.interface.pose import R_WRIST, normalise, synthetic_log

SUB = {s.name: s for s in POSE_SUBGRAPHS}


def vis_with(hidden=()):
    v = np.full(33, 0.95)
    v[list(hidden)] = 0.0
    return v


def test_skeletons_are_consistent():
    assert MP_POSE33.n == 33 and HAND21.n == 21
    for sk in (MP_POSE33, HAND21):
        assert len(set(sk.names)) == sk.n
        assert all(0 <= a < sk.n and 0 <= b < sk.n for a, b in sk.edges)
    assert MP_POSE33.idx("right_wrist") == (R_WRIST,)


def test_full_body_matches_pose_normalise():
    fr = synthetic_log(seconds=1)[0]
    np.testing.assert_allclose(SUB["full_body"].normalise(fr.lm), normalise(fr))


def test_subgraph_rejects_required_outside_nodes():
    with pytest.raises(ValueError):
        Subgraph("bad", MP_POSE33, (11, 12), (16,), (11, 12))


def test_selector_picks_richest_then_degrades_when_legs_leave():
    sel = SubgraphSelector()
    assert sel.update(vis_with()).name == "full_body"
    legs = range(23, 33)  # laptop on lap: hips and legs not visible
    for _ in range(3):
        sub = sel.update(vis_with(legs))
    assert sub.name == "upper_body"


def test_selector_ignores_single_frame_flicker():
    sel = SubgraphSelector()
    sel.update(vis_with())
    assert sel.update(vis_with(range(23, 33))).name == "full_body"
    assert sel.update(vis_with()).name == "full_body"


def test_selector_budget_and_recovery_hysteresis():
    sel = SubgraphSelector(budget=10)
    sub = sel.update(vis_with())
    assert sub.n <= 10
    sel.budget = None
    for _ in range(sel.up_frames - 1):
        sel.update(vis_with())
    assert sel.current.n <= 10
    assert sel.update(vis_with()).name == "full_body"


def test_selector_none_when_nothing_usable():
    sel = SubgraphSelector()
    for _ in range(3):
        sub = sel.update(None)
    assert sub is None


def hand_frame(shift=(0.0, 0.0), scale=1.0, t=0.0):
    from kineticcomputing.interface.hand import HandFrame

    img = np.zeros((21, 2))
    img[9] = [0.0, -0.1]  # middle MCP above the wrist (image y down)
    img = img * scale + np.array([0.5, 0.5]) + np.array(shift)
    return HandFrame(t, np.zeros((21, 3)), np.full(21, 0.9), 0.0, img)


def test_hand_normaliser_origin_axes_and_depth_proxy():
    from kineticcomputing.interface.graph import HandNormaliser

    hn = HandNormaliser(aspect=1.0, unit_sw=1.0)
    np.testing.assert_allclose(hn(hand_frame())[0], [0, 0, 0], atol=1e-12)
    up = hn(hand_frame(shift=(0.0, -0.1)))[0]  # image y decreases = hand moves up
    assert up[1] == pytest.approx(1.0) and up[0] == pytest.approx(0.0)
    assert hn(hand_frame(shift=(0.1, 0.0)))[0][0] == pytest.approx(1.0)
    assert hn(hand_frame(scale=1.5))[0][2] == pytest.approx(0.5)


def test_hand_normaliser_missing_and_reset():
    from kineticcomputing.interface.graph import HandNormaliser
    from kineticcomputing.interface.hand import HandFrame

    hn = HandNormaliser()
    assert hn(HandFrame(0.0, None, None)) is None
    hn(hand_frame())
    hn.reset()
    assert hn(hand_frame(shift=(0.2, 0.0)))[0][0] == pytest.approx(0.0)
