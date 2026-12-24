import inspect

import numpy as np

from kineticcomputing.interface.controlmode import Flux
from kineticcomputing.interface.wind_tpc import Substrate, WindTPC, embed, slice_state


def oscillating(T, dt=1 / 30, period=2.0):
    """A deterministic planar wind: a Gaussian source that moves and reverses, driven through the substrate itself."""
    sub = Substrate()
    n = sub.n
    g = np.linspace(-1, 1, n)
    X, Y = np.meshgrid(g, g, indexing="ij")
    s = np.zeros((2, n, n, 2))
    out = []
    for i in range(T):
        t = i * dt
        blob = np.exp(-((X - 0.5 * np.sin(2 * np.pi * t / period)) ** 2 + Y**2) / (2 * 0.3**2))
        u = np.zeros((n, n, 2))
        u[..., 0] = 0.15 * blob * np.cos(2 * np.pi * t / period)
        s = sub.step(s, u, dt)
        out.append((t, s))
    return out


def test_planar_step_matches_flux_on_z_invariant_field():
    rng = np.random.default_rng(0)
    fl = Flux()
    n = fl.n
    F = rng.normal(size=(n, n, 2)) * 0.3
    P = rng.normal(size=(n, n, 2)) * 0.3
    u = rng.normal(size=(n, n, 2)) * 0.1
    fl.grid[..., :2] = F[:, :, None, :]
    fl.mom[..., :2] = P[:, :, None, :]
    fl.drive[..., :2] = u[:, :, None, :]
    fl.step(1 / 30)
    got = Substrate.from_flux(fl).step(np.stack([F, P]), u, 1 / 30)
    assert np.allclose(slice_state(fl), got, atol=1e-12)


def test_predictor_sees_only_time_and_wind():
    assert list(inspect.signature(WindTPC.observe).parameters) == ["self", "t", "s"]
    assert list(inspect.signature(WindTPC.forecast).parameters) == ["self", "s", "h"]
    names = " ".join(f for f in WindTPC.__dataclass_fields__) + " " + " ".join(vars(WindTPC()))
    assert not any(w in names.lower() for w in ("cue", "pose", "node", "target", "slot"))


def test_forecast_is_causal_and_read_only():
    tr = oscillating(200)
    m = WindTPC()
    for t, s in tr[:150]:
        m.observe(t, s)
    before = m.state_dict()
    a = m.forecast(h=20)
    b = m.forecast(h=20)
    assert np.array_equal(a.F, b.F)
    assert all(np.array_equal(np.asarray(before[k]), np.asarray(m.state_dict()[k])) for k in ("A", "B", "z"))
    m2 = WindTPC()
    for t, s in tr[:150]:
        m2.observe(t, s)
    assert np.array_equal(m2.forecast(h=20).F, a.F)  # the same past gives the same forecast, whatever follows


def test_freeze_unfreeze_reset():
    tr = oscillating(120)
    m = WindTPC()
    for t, s in tr[:60]:
        m.observe(t, s)
    m.freeze()
    A, B = m.A.copy(), m.B.copy()
    for t, s in tr[60:]:
        m.observe(t, s)
    assert np.array_equal(A, m.A) and np.array_equal(B, m.B)
    m.unfreeze()
    m.observe(tr[-1][0] + 1 / 30, tr[-1][1])
    assert not np.array_equal(A, m.A)
    m.reset()
    assert np.allclose(m.A, m.a0 * np.eye(m.L)) and np.array_equal(m.B, np.eye(m.L)) and m.s is None and m.n_obs == 0


def test_enabling_it_cannot_change_the_passive_trajectory():
    rng = np.random.default_rng(1)
    plain, watched = Flux(), Flux()
    m = WindTPC(sub=Substrate.from_flux(watched))
    for i in range(60):
        d = rng.normal(size=(watched.n, watched.n, watched.n, 3)) * 0.05
        for fl in (plain, watched):
            fl.drive[:] = d
            fl.step(1 / 30)
        view = slice_state(watched)
        snap = view.copy()
        m.observe(i / 30, view)
        m.forecast(h=5)
        assert np.array_equal(view, snap)  # the input is not touched
    assert np.array_equal(plain.grid, watched.grid) and np.array_equal(plain.mom, watched.mom)


def test_learning_beats_coast_on_a_reversing_source_and_stays_stable():
    tr = oscillating(700)

    def score(m):
        ef, ec = [], []
        for i, (t, s) in enumerate(tr[:-30]):
            m.observe(t, s)
            if i >= 500 and i % 5 == 0:
                tgt = tr[i + 30][1][0]
                ef.append(np.linalg.norm(m.forecast(h=30).F[-1] - tgt))
                ec.append(np.linalg.norm(m.coast(h=30).F[-1] - tgt))
        return np.mean(ef), np.mean(ec)

    slow = dict(k=3, sig_z=0.01, decay=1.0)  # the regime this trace needs: a source that persists and rotates
    learned, coast = score(WindTPC(**slow))
    assert learned < 0.6 * coast
    m = WindTPC(**slow)
    m.freeze()
    frozen, _ = score(m)
    assert frozen > 0.9 * coast  # without learning A the latent only decays: no better than coast
    assert m.spectral_radius() <= m.rho_a + 1e-9


def test_embed_is_planar():
    F2 = np.ones((12, 12, 2))
    g = embed(F2)
    assert g.shape == (12, 12, 12, 3) and not g[..., 2].any() and np.array_equal(g[:, :, 5, :2], F2)


def test_default_forecast_does_not_overshoot_the_observed_wind():
    tr = oscillating(300)
    m = WindTPC()
    peak_obs = peak_fc = 0.0
    for i, (t, s) in enumerate(tr):
        m.observe(t, s)
        peak_obs = max(peak_obs, float(np.abs(s[0]).max()))
        if i % 10 == 0:
            peak_fc = max(peak_fc, float(np.abs(m.forecast(h=30).F).max()))
    assert peak_fc < 1.5 * peak_obs


def _reference_step(sub, s, u, dt):
    """The padded-slice stencil the matmul step replaced."""
    F, P = np.array(s[..., 0, :, :, :]), np.array(s[..., 1, :, :, :])
    m = sub.substeps(dt)
    h = dt / m
    den = sub.rho + sub.gamma_s * h
    for _ in range(m):
        lap = (sub._sum4(F) - 4.0 * F) / sub.dx2
        P = (sub.rho * P + h * (sub.kappa * u - sub.k_s * F + sub.c**2 * lap)) / den
        F = F + h * P
    if sub.diffuse > 0:
        F = F + min(sub.diffuse * dt, 0.2) * (sub._sum4(F) - 4.0 * F) / 6.0
    return np.stack([F, P], axis=-4)


def test_matmul_substrate_step_matches_the_padded_stencil():
    from kineticcomputing.interface.wind_tpc import Substrate

    rng = np.random.default_rng(0)
    for sub in (Substrate(), Substrate(c=1.2, n=8)):  # the second needs substeps
        s, u = rng.normal(size=(3, 2, sub.n, sub.n, 2)), rng.normal(size=(3, sub.n, sub.n, 2))
        for dt in (1 / 30, 0.07):
            assert np.allclose(sub.step(s, u, dt), _reference_step(sub, s, u, dt), atol=1e-12, rtol=0)
            assert np.allclose(sub.step(s[0], u[0], dt), _reference_step(sub, s[0], u[0], dt), atol=1e-12, rtol=0)
