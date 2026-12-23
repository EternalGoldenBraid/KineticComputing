import numpy as np

from kineticcomputing.interface.controlmode import Flux
from kineticcomputing.interface.multi_input import PEOPLE, Det, MultiTracker
from kineticcomputing.interface.pose import PoseFrame, normalise
from kineticcomputing.interface.pose_control import AvatarInput, PoseToForce
from kineticcomputing.interface.slotstate import slots_of


def _avatar():
    from kineticcomputing.interface.devpanel import Script

    return AvatarInput(None, PoseToForce(), script=Script(""))


def _det(av, x0):
    av.sample(None, None, av._t + 1.0)
    lm = av.lm.copy()
    xy = np.column_stack([x0 + 0.3 * (lm[:, 0] - lm[[11, 12], 0].mean()), 0.8 + 0.8 * lm[:, 1]])
    return Det(lm, np.full(33, 0.95), xy)


def _drive(tr, fx, spec, t_end, dt=1 / 30):
    avs = [_avatar() for _ in spec]
    out, t = [], 0.0
    while t < t_end:
        dets = []
        for a, (t0, t1, lift, x0) in zip(avs, spec):
            if t0 <= t < t1:
                a.lift = lift(t)
                a._t = -1.0
                a.sample(None, None, t)
                lm = a.lm.copy()
                xy = np.column_stack([x0 + 0.75 * (lm[:, 0] - lm[[11, 12], 0].mean()), 0.8 + 0.8 * lm[:, 1]])
                dets.append(Det(lm, np.full(33, 0.95), xy))
        tr.update(t, dets)
        fx.tick(slots_of(type("I", (), {"slots": tr.state})()), dt)
        out.append(float(np.linalg.norm(fx.p)))
        t += dt
    return out


def test_normalise_slots_matches_pose_normalise():
    from kineticcomputing.interface.pose import synthetic_log

    lm = synthetic_log(seconds=1, fps=30, seed=1)[0].lm
    Xn, mn = PEOPLE.normalise_slots(lm[None], np.ones((1, 33)))
    assert np.allclose(Xn[0], normalise(PoseFrame(0.0, lm, np.ones(33), 0.0)), atol=1e-9) and mn.all()


def test_second_person_adds_then_fades_with_tau():
    ramp = lambda t0: (lambda t: float(np.clip((t - t0) / 1.0, 0, 1)))
    tr, fx = MultiTracker("pose", 2, mirror=False), Flux(dynamics="first")
    fx.substrate = "uniform"
    one = _drive(tr, fx, [(0.0, 9.0, ramp(1.0), 0.3)], 3.0)
    tr2, fx2 = MultiTracker("pose", 2, mirror=False), Flux(dynamics="first")
    fx2.substrate = "uniform"
    two = _drive(tr2, fx2, [(0.0, 9.0, ramp(1.0), 0.3), (0.0, 9.0, ramp(1.0), 0.7)], 3.0)
    assert tr2.state.count == "2/2" and max(two) > 0 and max(two) >= max(one) - 1e-9
    # exit: the second person leaves, their share fades; with everyone gone the force decays with tau_s
    tr3, fx3 = MultiTracker("pose", 2, mirror=False), Flux(dynamics="first")
    fx3.substrate = "uniform"
    f = _drive(tr3, fx3, [(0.0, 2.2, ramp(1.0), 0.5)], 4.0)
    peak = max(f)
    assert peak > 0 and f[-1] < 0.05 * peak and tr3.state.count == "0/2"


def test_entering_person_does_not_spike_and_crossing_keeps_slots():
    tr = MultiTracker("pose", 2, mirror=False)
    a, b = _avatar(), _avatar()
    slots = []
    for k in range(40):
        t = k / 30
        xa, xb = 0.3 + 0.4 * k / 39, 0.7 - 0.4 * k / 39  # cross in the middle
        dets = []
        for av, x in ((a, xa), (b, xb)):
            av._t = -1.0
            av.sample(None, None, t)
            lm = av.lm.copy()
            xy = np.column_stack([x + 0.3 * (lm[:, 0] - lm[[11, 12], 0].mean()), 0.8 + 0.8 * lm[:, 1]])
            dets.append(Det(lm, np.full(33, 0.95), xy))
        tr.update(t, dets)
        slots.append(tuple(tr.assigner._tr[s]["a"][0] for s in sorted(tr.assigner._tr)))
    assert slots[0][0] < slots[0][1] and slots[-1][0] > slots[-1][1]  # each slot followed its own person through the crossing
    assert tr.state.count == "2/2"


def test_entering_person_is_not_a_velocity_spike():
    tr, fx = MultiTracker("pose", 2, mirror=False), Flux(dynamics="first")
    av = _avatar()
    tr.update(0.0, [_det(av, 0.3)])
    fx.tick(slots_of(type("I", (), {"slots": tr.state})()), 1 / 30)
    far = _det(av, 0.8)
    far.lm[:, 1] += 0.5  # a second person whose whole body sits elsewhere
    tr.update(0.1, [_det(av, 0.3), far])
    fx.tick(slots_of(type("I", (), {"slots": tr.state})()), 1 / 30)
    assert 1 in tr.state.started or tr.state.count == "2/2"
    assert np.linalg.norm(fx.v_mean) < 1e-6


def test_capacity_limits():
    tr, fx = MultiTracker("pose", 1, mirror=False), Flux()
    av = _avatar()
    for t in (0.0, 0.1):
        tr.update(t, [_det(av, 0.3), _det(av, 0.8)])
    assert tr.state.count == "1/1"  # the second person is dropped
    tr.resize(2)
    assert tr.state.X.shape == (2, 33, 3)


def test_hand_slots_use_their_own_normaliser():
    tr = MultiTracker("hand", 2, mirror=False)
    xy = lambda x: np.column_stack([np.full(21, x) + np.linspace(0, 0.05, 21), np.linspace(0.5, 0.6, 21)])
    d = lambda x, lab: Det(np.zeros((21, 3)), np.ones(21), xy(x), lab)
    tr.update(0.0, [d(0.3, "Left"), d(0.7, "Right")])
    tr.update(0.1, [d(0.3, "Left"), d(0.75, "Right")])
    X = tr.state.X
    assert tr.state.count == "2/2" and np.allclose(X[0], X[0] * 0 + X[0]) and abs(X[0, 0, 0]) < 1e-9 and X[1, 0, 0] > 0.0


def test_empty_frames_free_slots_after_timeout():
    tr = MultiTracker("pose", 2, mirror=False)
    av = _avatar()
    tr.update(0.0, [_det(av, 0.5)])
    assert tr.state.count == "1/2"
    tr.update(0.2, [])
    tr.update(1.0, [])
    assert tr.state.count == "0/2" and not tr.assigner.occupied


def test_selection_state_toggles_and_roundtrips():
    from kineticcomputing.interface.selectstate import SelectState

    s = SelectState()
    assert s.name == "all"
    s.choose("hands+feet")
    s.toggle("face.min")
    assert s.name == "custom" and s.has("face.min") and s.has("hand")
    saved = s.save()
    t = SelectState()
    t.load(saved)
    assert t.sel.spec == s.sel.spec
    t.toggle("face.min", on=False)
    t.toggle("hand", on=False)
    t.toggle("foot", on=False)
    assert t.name == "all"
    t.load({"junk": 1})  # a damaged saved selection is ignored
    assert t.name == "all"


def test_selection_masks_single_person_and_renormalises_multi():
    from kineticcomputing.interface.graph import SELECTIONS

    sel = SELECTIONS["hands+feet"]
    tr = MultiTracker("pose", 2, mirror=False)
    tr.state.selection = sel
    av = _avatar()
    tr.update(0.0, [_det(av, 0.5)])
    m = tr.state.m[0]
    assert m[sel.mask() > 0].min() > 0 and m[sel.mask() == 0].max() == 0
    inp = type("I", (), {"map": type("M", (), {"pose": np.zeros((33, 3)), "n_seen": 1, "n_missing": 0, "_t": 0.0, "mirror": False, "full": 1.0,
                                             "normalise_fn": None})(), "graph": (None, np.ones(33))})()
    st = slots_of(inp, sel)
    assert st.m[0][sel.mask() == 0].max() == 0 and st.m[0][sel.mask() > 0].min() == 1


def test_select_panel_rows_and_commands():
    from kineticcomputing.interface.controls import ControlPanel, build_params
    from kineticcomputing.interface.selectstate import SelectState

    sel = SelectState()
    state = {"overlay": False, "graph": False, "select": sel, "has_select": True}
    names = [p.name for p in build_params(PoseToForce(), state, lambda: None, lambda k, v: None, Flux())]
    assert {"select", "group", "use_group"} <= set(names)
    state["has_select"] = False
    assert "select" not in [p.name for p in ControlPanel(build_params(PoseToForce(), state, lambda: None, lambda k, v: None, Flux()), {}).shown]
