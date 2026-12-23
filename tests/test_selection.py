import numpy as np
import pytest

from kineticcomputing.interface.graph import (
    GROUPS, MP_POSE33, SELECTIONS, Selection, chain, effective_mask, load_presets, save_presets,
)

P = MP_POSE33.idx


def body(seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((33, 3)) * 0.3, np.full(33, 0.95)


def test_groups_include_feet_and_hands():
    g = GROUPS["mp_pose33"]
    assert set(g["foot.left"]) == set(P("left_ankle", "left_heel", "left_foot_index"))
    assert len(g["foot"]) == 6 and len(g["hand"]) == 8 and len(g["face.min"]) == 3 and len(g["face.full"]) == 11


def test_chain_follows_skeleton_edges():
    assert chain(MP_POSE33, "left_ankle", "left_hip") == P("left_ankle", "left_knee", "left_hip")
    assert chain(MP_POSE33, "left_wrist", "left_shoulder") == P("left_wrist", "left_elbow", "left_shoulder")
    with pytest.raises(ValueError):
        chain(MP_POSE33, "left_eye", "left_ankle")


def test_selection_mask_unions_groups_chains_and_nodes():
    sel = Selection("t", "mp_pose33", ("face.min", ("chain", "left_hip", "left_ankle"), ("nodes", "right_wrist")))
    assert set(sel.nodes()) == set(P("nose", "left_eye", "right_eye", "left_hip", "left_knee", "left_ankle", "right_wrist"))
    assert sel.mask().sum() == 7
    with pytest.raises(KeyError):
        Selection("bad", "mp_pose33", ("nope",)).nodes()


def test_effective_mask_composes_with_visibility_and_slots():
    sel = SELECTIONS["foot"]
    m = np.ones((2, 33))
    m[1] = 0.0  # empty slot
    me = effective_mask(m, sel)
    assert me.shape == (2, 33) and me[0].sum() == 3 and me[1].sum() == 0


def test_normalise_uses_only_selected_nodes_and_matches_across_layouts():
    X, m = body()
    sel = SELECTIONS["foot"]
    Xn, me = sel.normalise(X, m)
    far = X.copy()
    far[[n for n in range(33) if n not in sel.nodes()]] += 100.0  # nodes outside the selection must not matter
    np.testing.assert_allclose(sel.normalise(far, m)[0][list(sel.nodes())], Xn[list(sel.nodes())])
    Xs, ms = sel.normalise(np.stack([X, X]), np.stack([m, m]))
    np.testing.assert_allclose(Xs[1], Xn)
    heel, toe = P("left_heel", "left_foot_index")
    assert np.linalg.norm(Xn[heel] - Xn[toe]) == pytest.approx(1.0)  # unit = anchor distance


def test_unusable_selection_is_masked_like_an_empty_slot():
    X, m = body()
    sel = SELECTIONS["foot"]
    m[P("left_heel")[0]] = 0.0  # anchor node unseen
    Xn, me = sel.normalise(X, m)
    assert not me.any() and not Xn.any()
    Xn, me = SELECTIONS["hands+feet"].normalise(X, np.where(np.isin(np.arange(33), [15]), 0.95, 0.0))
    assert not me.any()  # centroid selection needs two visible nodes


def test_centroid_selection_is_translation_and_scale_invariant():
    X, m = body()
    sel = SELECTIONS["hands+feet"]
    a = sel.normalise(X, m)[0]
    b = sel.normalise(X * 2.5 + np.array([1.0, -2.0, 3.0]), m)[0]
    np.testing.assert_allclose(a, b, atol=1e-9)


def test_presets_roundtrip(tmp_path):
    save_presets(tmp_path / "p.json")
    back = load_presets(tmp_path / "p.json")
    assert back == SELECTIONS
    assert (back["leg-to-hip"].mask() == SELECTIONS["leg-to-hip"].mask()).all()
