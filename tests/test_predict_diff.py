import time
from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

torch = pytest.importorskip("torch")

from kineticcomputing.interface import predict as np_pred  # noqa: E402
from kineticcomputing.interface import predict_diff as pd  # noqa: E402

TH = np_pred.Theta()
WIN = pd.Window(x0=np.r_[np.zeros(3), [0.6, 0, 0], [0.3, 0, 0], [0, 0.1, 0]], cue=np.array([0.3, 0, 0]), h=30, dt=1 / 30)
LOSS = pd.Loss(q=0.05)


def _cos(a, b):
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def test_torch_rollout_matches_numpy():
    means, _ = np_pred.rollout(WIN.x0, np.zeros((12, 12)), None, TH, WIN.h, WIN.dt, "coast")
    x = pd.rollout(pd.to_vec(TH), torch.as_tensor(WIN.x0), None, WIN.dt, WIN.h)
    np.testing.assert_allclose(x.numpy(), means, atol=1e-12)


def test_bptt_matches_numpy_finite_differences():
    g = pd.grad_bptt(TH, WIN, "coast", LOSS)
    for n in ("gamma", "mass", "k_s", "rho"):
        e = 1e-5
        fd = (pd.rollout_loss(replace(TH, **{n: getattr(TH, n) + e}), WIN, "coast", LOSS) - pd.rollout_loss(replace(TH, **{n: getattr(TH, n) - e}), WIN, "coast", LOSS)) / (2 * e)
        assert g[pd.NAMES.index(n)] == pytest.approx(fd, rel=1e-5)


def test_energy_is_target_term_at_the_rollout():
    th = pd.to_vec(TH)
    x = pd.rollout(th, torch.as_tensor(WIN.x0), None, WIN.dt, WIN.h)
    E = pd.energy(th, x, torch.as_tensor(WIN.x0), torch.zeros(WIN.h, 3), torch.as_tensor(WIN.cue), WIN.dt, "coast", LOSS)
    assert float(E) == pytest.approx(pd.rollout_loss(TH, WIN, "coast", LOSS), rel=1e-12)


def test_relaxed_local_gradient_agrees_with_bptt_in_direction_and_tends_to_it_in_size():
    g = pd.grad_bptt(TH, WIN, "coast", LOSS)
    ratios = []
    for q in (0.2, 0.05, 0.01):
        loss = pd.Loss(q=q)
        x, _ = pd.infer_latents(TH, WIN, "coast", loss, 300)
        gl = pd.grad_local(TH, WIN, x, "coast", loss)
        assert _cos(g, gl) > 0.99
        ratios.append(np.linalg.norm(gl) / np.linalg.norm(g))
    assert ratios[0] < ratios[1] < ratios[2] < 1.0  # the weak constraint shrinks the gradient; it returns as q -> 0




def _joint(ratio, iters):
    th, xs = TH, pd.init_latents(TH, WIN, LOSS)
    for _ in range(iters):
        th, xs, E, _ = pd.joint_step(th, xs, WIN, 0.3, ratio * 0.3, 0.0, TH, ("gamma",), 1.0, 0.9, LOSS)
    return th.gamma


def test_joint_step_reaches_bptt_optimum_for_small_ratio_and_fails_for_large():
    opt = minimize_scalar(lambda gm: pd.rollout_loss(replace(TH, gamma=gm), WIN, "coast", LOSS), bounds=(1.0, 4.0), method="bounded").x
    assert _joint(0.1, 6000) == pytest.approx(opt, rel=0.05)
    assert abs(_joint(1.0, 1500) - opt) > 0.3 * opt  # ratio too large: the latents lag theta and it oscillates into the trust bound


def test_adapt_step_rate_limit_trust_region_and_regulariser():
    new, _, info = pd.adapt_step(TH, WIN, 10.0, 0.0, TH, "bptt")
    assert info["clipped"] and abs(new.gamma / TH.gamma - 1) <= 0.0205 and new.mass == TH.mass and new.kappa == TH.kappa
    th = TH
    for _ in range(50):
        th, _, _ = pd.adapt_step(th, WIN, 10.0, 0.0, TH, "bptt")
    assert th.gamma <= TH.gamma * 1.5 + 1e-12
    new, xs, _ = pd.adapt_step(replace(TH, gamma=2.0), WIN, 1e-2, 1e3, TH, "pc")
    assert new.gamma < 2.0 and xs  # lam pulls towards theta0
    with pytest.raises(ValueError):
        pd.adapt_step(TH, WIN, 1.0, 0.0, TH, "nope")


def test_gradient_step_is_fast():
    pd.grad_bptt(TH, WIN)
    xs = pd.init_latents(TH, WIN, LOSS)
    t_b, t_j = [], []
    for _ in range(15):
        t = time.perf_counter()
        pd.grad_bptt(TH, WIN)
        t_b.append(time.perf_counter() - t)
        t = time.perf_counter()
        pd.joint_step(TH, xs, WIN, 0.3, 0.01, loss=LOSS)
        t_j.append(time.perf_counter() - t)
    assert min(t_b) < 5e-2 and min(t_j) < 5e-2  # generous: a load-independent bound, not a gate on speed
