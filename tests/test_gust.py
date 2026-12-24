import numpy as np
import pytest

from kineticcomputing.interface.controlmode import Flux
from kineticcomputing.interface.gust import (MultiPointerTracker, PointerTracker, coarsen, gust, gust_force, pointer, pointers,
                                             set_flux_drive, shape, top_level)
from kineticcomputing.interface.graph import HAND21, MP_POSE33, SELECTIONS, block_adjacency
from kineticcomputing.interface.hexcell import HexLattice
from kineticcomputing.interface.physics import Sphere
from kineticcomputing.interface.wind_tpc import slice_state

POS = np.array([[0.4, 0.1], [-0.2, 0.5], [0.0, -0.3], [0.7, 0.7]])


def test_shape_matches_flux():
    f = Flux()
    for v in ([0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.1, 0.1, 0.0], [1.0, -2.0, 0.0]):
        assert np.allclose(shape(np.array(v)), f.shape(np.array(v)))


def test_pointer_is_the_weighted_mean():
    assert np.allclose(pointer(POS), POS.mean(0))
    assert np.allclose(pointer(POS, weights=[1, 0, 0, 0]), POS[0])
    assert np.allclose(pointer(POS, weights=[1, 1, 1, 1], ok=[0, 1, 1, 0]), POS[1:3].mean(0))
    assert pointer(POS, ok=np.zeros(4)) is None


def test_gust_is_a_gaussian_bump_along_u():
    p, u = np.array([0.5, 0.0]), np.array([0.6, -0.2])
    assert np.allclose(gust(p, p, u, 0.2), u)
    d = 0.2
    assert np.allclose(gust(p + [0, d], p, u, 0.2, gain=2.0), 2 * np.exp(-0.5) * u)
    assert np.linalg.norm(gust([-0.9, 0.0], p, u, 0.1)) < 1e-12
    assert np.allclose(gust_force([0.5, 0.0, 0.3], p, u, 0.2), [*u, 0.0])
    assert np.allclose(gust([[0, 0], [1, 1]], p, u, np.inf), u)
    with pytest.raises(NotImplementedError):
        gust(p, p, u, 0.2, mode="sink")


def test_infinite_reach_through_flux_is_the_uniform_wind():
    u = np.array([0.5, 0.1])
    ref = Flux()  # private reference: the same drive written directly as one uniform vector on every cell
    ref.drive[..., :2] = shape(u)
    f = Flux()
    set_flux_drive(f, np.array([0.3, 0.3]), u, 1e9)
    for _ in range(120):
        ref.step(1 / 60)
        f.step(1 / 60)
    assert np.abs(ref.grid[..., :2]).max() > 0.3
    assert np.allclose(f.grid[..., :2], ref.grid[..., :2], atol=1e-9)
    assert np.allclose(f.sample(np.array([0.3, -0.4, 0.2])), ref.sample(np.array([0.3, -0.4, 0.2])), atol=1e-9)


def test_flux_field_is_local_and_planar():
    f = Flux()
    p = np.array([0.4, 0.1])
    set_flux_drive(f, p, np.array([0.6, 0.0]), 0.15)
    assert np.all(f.drive[..., 2] == 0) and np.allclose(f.drive[:, :, 0], f.drive[:, :, -1])
    for _ in range(60):
        f.step(1 / 60)
    assert slice_state(f).shape == (2, 12, 12, 2)
    assert np.linalg.norm(f.sample(np.array([*p, 0.0]))) > 5 * np.linalg.norm(f.sample(np.array([-0.8, -0.8, 0.0])))
    set_flux_drive(f, None, np.zeros(2), 0.15)
    assert not f.drive.any()


def test_gust_with_depth_zero_wells_changes_nothing():
    L = HexLattice(depth=0.0)
    a, b = Sphere(), Sphere()
    for _ in range(100):
        g = gust_force(a.r, np.array([0.1, 0.0]), np.array([0.5, 0.2]), 0.4, gain=3.0)
        a.step(g)
        b.step(g + L.force(b.r))
    assert np.array_equal(a.r, b.r)


def test_pointer_tracker():
    tr = PointerTracker()
    p, u = tr(POS, [1, 0, 0, 0], np.ones(4), 0.0)
    assert not u.any()
    p, u = tr(POS + [0.1, 0.0], [1, 0, 0, 0], np.ones(4), 0.1)
    assert np.allclose(u, [1.0, 0.0])
    p, u = tr(POS, [1, 0, 0, 0], np.zeros(4), 0.2)
    assert p is None and not u.any()


def grid(n=4):
    A = np.zeros((n * n, n * n))
    for r in range(n):
        for c in range(n):
            i = n * r + c
            if c < n - 1:
                A[i, i + 1] = A[i + 1, i] = 1
            if r < n - 1:
                A[i, i + n] = A[i + n, i] = 1
    return A


def blocks(labels):
    return sorted(tuple(np.flatnonzero(labels == j)) for j in range(labels.max() + 1))


def test_coarsen_grid_4x4_to_2x2_to_1x1():
    A = grid()
    lab, n = coarsen(A, 0)
    assert n == 16 and list(lab) == list(range(16))
    lab, n = coarsen(A, 1)
    assert n == 8 and all(len(b) == 2 for b in blocks(lab))
    lab, n = coarsen(A, 2)
    assert n == 4 and blocks(lab) == [(0, 1, 4, 5), (2, 3, 6, 7), (8, 9, 12, 13), (10, 11, 14, 15)]
    assert coarsen(A, 3)[1] == 2 and coarsen(A, 4)[1] == 1 and coarsen(A, 9)[1] == 1 and top_level(A) == 4
    lab, n = coarsen(A, 1, rounds=2)  # two rounds per level: 16 -> 4 -> 1
    assert n == 4 and coarsen(A, 2, rounds=2)[1] == 1


def test_coarsen_selection_marks_unselected_and_hands_merge_only_at_the_top():
    sel = SELECTIONS["hand-torso"].nodes()
    lab, n = coarsen(MP_POSE33, 0, nodes=sel)
    assert n == len(sel) and (lab == -1).sum() == 33 - len(sel)
    A = block_adjacency(HAND21, 2)
    top = top_level(A)
    for lv in range(top):
        lab, n = coarsen(A, lv)
        assert n > 1 and not set(lab[:21]) & set(lab[21:])  # a left-hand cluster never contains right-hand nodes
    assert coarsen(A, top)[1] == 1
    counts = [coarsen(HAND21, lv)[1] for lv in range(top_level(HAND21) + 1)]
    assert counts[0] == 21 and counts[-1] == 1 and all(np.diff(counts) < 0)


def test_gust_sums_over_pointers():
    P, U = np.array([[0.5, 0.0], [-0.5, 0.0]]), np.array([[0.6, 0.0], [0.0, 0.4]])
    r = np.array([0.0, 0.0])
    assert np.allclose(gust(r, P, U, 0.5), gust(r, P[0], U[0], 0.5) + gust(r, P[1], U[1], 0.5))
    assert not gust(r, np.zeros((0, 2)), np.zeros((0, 2)), 0.5).any()


def test_coarsest_level_equals_the_one_pointer_result():
    rng = np.random.default_rng(0)
    pos = rng.uniform(-0.5, 0.5, (21, 2))
    w = rng.uniform(0.5, 1.0, 21)
    lab, n = coarsen(HAND21, top_level(HAND21))
    P, ids = pointers(pos, w, None, lab)
    assert n == 1 and np.allclose(P[0], pointer(pos, w))
    one, multi = PointerTracker(), MultiPointerTracker(lab)
    for k in range(5):
        pos = pos + rng.normal(0, 0.02, pos.shape)
        p1, u1 = one(pos, w, np.ones(21), k * 0.1)
        pm, um = multi(pos, w, np.ones(21), k * 0.1)
        assert np.allclose(pm[0], p1) and np.allclose(um[0], u1)
    r = np.array([0.1, 0.2])
    assert np.array_equal(gust(r, pm, um, 0.3, shaped=True), gust(r, p1, u1, 0.3, shaped=True))


def test_multi_tracker_two_hands_and_dropout():
    A = block_adjacency(HAND21, 2)
    lab, n = coarsen(A, top_level(A) - 1)
    tr = MultiPointerTracker(lab)
    pos = np.zeros((42, 2))
    pos[21:, 0] = 1.0
    ok = np.ones(42, bool)
    tr(pos, None, ok, 0.0)
    pos[:21, 0] += 0.1
    P, U = tr(pos, None, ok, 0.1)
    left = np.array([np.all(np.flatnonzero(lab == j) < 21) for j in tr.ids])
    assert len(P) == n and np.allclose(U[left, 0], 1.0) and np.allclose(U[~left, 0], 0.0)
    ok[21:] = False
    P, U = tr(pos, None, ok, 0.2)
    assert len(P) < n and len(tr.ids) == len(P)
    P, U = tr(pos, None, np.zeros(42, bool), 0.3)
    assert len(P) == 0
    f = Flux()
    set_flux_drive(f, P, U, 0.3)
    assert not f.drive.any()


def test_coarsen_of_the_body_is_mirror_symmetric():
    from kineticcomputing.interface.gust import mirror_of

    sg = mirror_of(MP_POSE33)
    assert MP_POSE33.names[sg[MP_POSE33.names.index("left_wrist")]] == "right_wrist"
    assert np.array_equal(sg[sg], np.arange(33))
    for nodes in (None, list(MP_POSE33.idx("left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist",
                                           "right_wrist", "left_hip", "right_hip", "left_pinky", "right_pinky"))):
        for lv in range(top_level(MP_POSE33, nodes) + 1):
            lab, n = coarsen(MP_POSE33, lv, nodes)
            assert all(len({lab[sg[i]] for i in np.flatnonzero(lab == j) if sg[i] in (nodes or range(33))}) <= 1 for j in range(n))
            assert (n == 1) == (lv == top_level(MP_POSE33, nodes) or n == 1)


def test_opposite_symmetric_hands_give_no_net_force_at_the_centre():
    from kineticcomputing.interface.gust_symmetry import Setup, net, run

    S = Setup()
    ts, Xs = S.frames(T=2.0)
    ms = S.present(len(ts))
    for lv in [None] + list(range(top_level(MP_POSE33, S.sel))):
        Fc, peak = run(ts, Xs, ms, lv, sel=S.sel)
        assert peak > 0.5 and net(Fc, peak) < 1e-12, lv
    ts, Xs = S.frames(T=2.0, amp_right=0.09)  # 40 % smaller right amplitude: a real net force
    assert net(*run(ts, Xs, ms, 1, sel=S.sel)) > 0.05


def test_hold_bridges_a_dropped_pointer():
    lab = np.array([0, 0, 1])
    pos = np.array([[0.0, 0], [0.1, 0], [1.0, 0]])
    tr = MultiPointerTracker(lab, hold=0.15)
    tr(pos, None, np.ones(3, bool), 0.0)
    tr(pos + [0.03, 0], None, np.ones(3, bool), 0.1)
    P, U = tr(pos + [0.06, 0], None, np.array([True, True, False]), 0.2)
    assert len(P) == 2 and list(tr.ids) == [0, 1] and np.allclose(U[1], [0.3, 0])  # held u of the lost pointer
    P, U = tr(pos + [0.09, 0], None, np.array([True, True, False]), 0.4)
    assert len(P) == 1


def test_anatomical_levels_symmetric_hands_separate_top_single_and_selection():
    from kineticcomputing.interface.gust import anatomical_top_level, coarsen_anatomical, mirror_of
    from kineticcomputing.interface.graph import HAND21

    sk, sg = MP_POSE33, mirror_of(MP_POSE33)
    top = anatomical_top_level(sk)
    counts = []
    for lv in range(top + 2):
        lab, n = coarsen_anatomical(sk, lv)
        counts.append(n)
        assert (lab >= 0).all() and lab.max() == n - 1
        for j in range(n):
            assert len({lab[sg[i]] for i in np.flatnonzero(lab == j)}) == 1  # mirror images
        lw, rw = sk.idx("left_wrist", "right_wrist")
        assert (lab[lw] != lab[rw]) == (lv < top)
    assert counts == [33, 24, 10, 6, 3, 1, 1]
    lab, n = coarsen_anatomical(sk, top)
    assert n == 1 and len(set(lab)) == 1
    P, ids = pointers(np.random.default_rng(0).normal(size=(33, 3)), None, None, lab)
    assert np.allclose(P[0], pointer(np.random.default_rng(0).normal(size=(33, 3)))[:2])
    sel = list(sk.idx("right_wrist", "right_pinky", "right_shoulder", "left_shoulder"))
    lab, n = coarsen_anatomical(sk, 2, sel)
    assert n == 2 and (lab[sel] >= 0).all() and (np.delete(lab, sel) == -1).all()
    assert [coarsen_anatomical(HAND21, lv)[1] for lv in range(5)] == [21, 11, 6, 2, 1]
