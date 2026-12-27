import numpy as np

from kineticcomputing.interface.fuse import Mapping
from kineticcomputing.interface.fuse_joint import Camera, JointFuser, trust_from_blend

DT = 1 / 30


def truth(T, N, rng):
    t = np.arange(T) * DT
    ph = rng.uniform(0, 6, (N, 2))
    return t, 0.3 * np.sin(2.0 * t[:, None, None] + ph[None])  # (T, N, 2), smooth


def sim(T=200, N=4, seed=0, drop=(0.4, 0.5)):
    rng = np.random.default_rng(seed)
    t, X = truth(T, N, rng)
    th = 0.3
    M = np.array([[1.1 * np.cos(th), -1.1 * np.sin(th), 0.05], [1.1 * np.sin(th), 1.1 * np.cos(th), -0.02]])
    m = Mapping(M)  # ir -> common
    cams = {"rgb": Camera(sd=0.04), "ir": Camera.from_mapping(m, sd=0.06, bias=0.01)}
    data = []
    for k in range(T):
        o = {}
        for name, cam, p in (("rgb", cams["rgb"], drop[0]), ("ir", cams["ir"], drop[1])):
            y = X[k] @ cam.A.T + cam.b + rng.normal(size=(N, 2)) * cam.sd
            conf = rng.uniform(0.5, 1.0, N)
            o[name] = (y, conf, rng.random(N) > p)
        data.append(o)
    return t, X, cams, data


def run(t, cams, data, active=None, N=4, **kw):
    jf = JointFuser(N, cams, **kw)
    if active:
        jf.set_active(active)
    return [jf.update(tk, o) for tk, o in zip(t, data)]


def rmse(post, X, skip=20):
    e = [np.nanmean((p.mean - X[k]) ** 2) for k, p in enumerate(post) if k >= skip]
    return float(np.sqrt(np.mean(e)))


def test_joint_beats_either_camera_alone_with_dropouts():
    r = []
    for seed in range(5):
        t, X, cams, data = sim(seed=seed)
        r.append([rmse(run(t, cams, data, a), X) for a in (None, ["rgb"], ["ir"])])
    both, rgb, ir = np.mean(r, 0)
    assert both < rgb < ir and both < 0.92 * rgb and all(row[0] < min(row[1:]) for row in r)


def test_filter_equals_the_batch_map_of_the_whole_history():
    t, X, cams, data = sim(T=25, N=1, seed=1)
    N, T = 1, 25
    jf = JointFuser(N, cams, q=5.0)
    for tk, o in zip(t, data):
        post = jf.update(tk, o)
    # batch: stack the states s_0..s_{T-1}, the diffuse prior, the dynamics factors and every available observation factor
    d = 4
    Lam = np.zeros((T * d, T * d))
    eta = np.zeros(T * d)
    Lam[:d, :d] += np.linalg.inv(np.diag([jf.p0, jf.p0, jf.v0, jf.v0]))
    F = np.eye(4)
    F[0, 2] = F[1, 3] = DT
    Q = np.zeros((4, 4))
    for a in (0, 1):
        Q[a, a], Q[a, a + 2], Q[a + 2, a], Q[a + 2, a + 2] = DT**3 / 3, DT**2 / 2, DT**2 / 2, DT
    Qi = np.linalg.inv(5.0 * Q)
    for k in range(T - 1):
        i, j = slice(k * d, (k + 1) * d), slice((k + 1) * d, (k + 2) * d)
        Lam[i, i] += F.T @ Qi @ F
        Lam[i, j] -= F.T @ Qi
        Lam[j, i] -= Qi @ F
        Lam[j, j] += Qi
    for k in range(T):
        for c, cam in cams.items():
            y, conf, ok = data[k][c]
            if not ok[0]:
                continue
            r = (cam.bias**2 + cam.sd**2 / max(conf[0], cam.conf_min))
            H = np.zeros((2, 4))
            H[:, :2] = cam.A
            i = slice(k * d, (k + 1) * d)
            Lam[i, i] += H.T @ H / r
            eta[i] += H.T @ (y[0] - cam.b) / r
    S = np.linalg.inv(Lam)
    last = slice((T - 1) * d, T * d)
    m = (S @ eta)[last]
    assert np.allclose(post.mean[0], m[:2], atol=1e-6) and np.allclose(post.cov[0], S[last, last][:2, :2], rtol=1e-5, atol=1e-9)


def test_a_missing_camera_adds_no_factor_and_the_share_shows_who_dominates():
    t, X, cams, data = sim(T=60, N=3, seed=2, drop=(0.0, 0.0))
    jf = JointFuser(3, cams)
    for k in range(59):
        jf.update(t[k], data[k])
    y, conf, _ = data[59]["rgb"]
    only_rgb = {"rgb": (y, conf, np.array([True, True, False]))}
    cov_before = jf.P[:, :2, :2].copy()
    post = jf.update(t[59], only_rgb)  # node 2 has no detection at all this frame: no factor, covariance grows
    assert post.cov[2, 0, 0] > cov_before[2, 0, 0] * 0.99 and post.share[2].sum() == 0
    assert post.dominant()[0] == "rgb" and post.share[0, 0] == 1.0
    full = JointFuser(3, cams)
    for k in range(60):
        pf = full.update(t[k], data[k])
    assert pf.share[0, 0] > pf.share[0, 1] > 0 and pf.dominant()[0] == "rgb"  # the lower-noise camera dominates
    full.set_active(["ir"])
    assert full.update(t[59] + DT, data[59]).dominant()[0] == "ir"


def test_trust_and_confidence_move_the_estimate_toward_the_trusted_camera():
    cams = {"a": Camera(sd=0.05), "b": Camera(sd=0.05)}
    ya, yb = np.array([[0.0, 0.0]]), np.array([[1.0, 0.0]])
    for ta, tb, expect in ((1, 1, 0.5), (3, 1, 0.25), (1, 3, 0.75)):
        jf = JointFuser(1, cams)
        jf.set_trust("a", ta), jf.set_trust("b", tb)
        p = jf.update(0.0, {"a": (ya, None, None), "b": (yb, None, None)})
        assert abs(p.mean[0, 0] - expect) < 0.01
    jf = JointFuser(1, cams)
    p = jf.update(0.0, {"a": (ya, np.array([1.0]), None), "b": (yb, np.array([0.25]), None)})
    assert p.mean[0, 0] < 0.25
    assert trust_from_blend(0.5) == (1.0, 1.0) and trust_from_blend(0.75)[1] > trust_from_blend(0.75)[0]


def test_miscalibrated_alternating_cameras_adapt_r_suppresses_jitter():
    """Two cameras with a calibration bias arriving on alternating ticks: adapt_r inflates R and suppresses belief flipping."""
    cams = {"a": Camera(sd=0.02), "b": Camera(sd=0.02)}
    ya = np.zeros((4, 2))
    yb = np.full((4, 2), [0.12, 0.0])  # persistent calibration disagreement

    def run_alt(adapt_r):
        jf = JointFuser(4, cams, adapt_r=adapt_r)
        means, sds = [], []
        for k in range(120):
            obs = {"a": (ya, None, None)} if k % 2 == 0 else {"b": (yb, None, None)}
            p = jf.update(k / 60.0, obs)
            if k >= 40:
                means.append(p.mean.copy())
                sds.append(float(np.nanmean(p.sd())))
        diffs = np.diff(np.array(means), axis=0)
        jitter = float(np.sqrt(np.nanmean(np.sum(diffs**2, axis=-1))))
        return jitter, float(np.mean(sds)), jf

    j_fixed, sd_fixed, _ = run_alt(0.0)
    j_adapt, sd_adapt, jf_adapt = run_alt(0.1)
    assert j_adapt < 0.8 * j_fixed, (j_fixed, j_adapt)
    assert sd_adapt > sd_fixed * 1.5, (sd_fixed, sd_adapt)
    assert jf_adapt.eff_sd("a") > 0.04 and jf_adapt.eff_sd("b") > 0.04
    assert np.isclose(jf_adapt.eff_sd("a"), jf_adapt.eff_sd("b"), rtol=1e-3)

