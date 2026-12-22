import numpy as np

from kineticcomputing.bvh import load_bvh
from kineticcomputing.inference import map_estimate
from kineticcomputing.model import Model
from kineticcomputing.sim import simulate

BVH = """HIERARCHY
ROOT A
{
\tOFFSET 0 0 0
\tCHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation
\tJOINT B
\t{
\t\tOFFSET 2 0 0
\t\tCHANNELS 3 Zrotation Yrotation Xrotation
\t\tEnd Site
\t\t{
\t\t\tOFFSET 0 0 0
\t\t}
\t}
}
MOTION
Frames: 2
Frame Time: 0.5
0 0 0 0 0 0 0 0 0
1 0 0 90 0 0 0 0 0
"""


def test_forward_kinematics(tmp_path):
    p = tmp_path / "m.bvh"
    p.write_text(BVH)
    m = load_bvh(str(p))
    assert m.names == ["A", "B"] and m.parents == [-1, 0] and m.fps == 2.0
    np.testing.assert_allclose(m.positions[0, 1], [2, 0, 0])
    np.testing.assert_allclose(m.positions[1, 1], [1, 2, 0], atol=1e-12)  # root moved, 90 deg about Z


def _small_model(T=8, **kw):
    rng = np.random.default_rng(0)
    truth = np.cumsum(rng.normal(size=(T, 3, 3)), axis=0)
    obs = simulate(
        truth, 0.1, imu_joints=np.array([0, 2]), sigma_cam=0.1, sigma_imu=0.5,
        cam_every=2, occlusions=[], rng=rng, dropout=0.0,
    )
    edges = np.array([[0, 1], [1, 2]])
    L = np.linalg.norm(truth[:, edges[:, 1]] - truth[:, edges[:, 0]], axis=2).mean(0)
    return truth, Model(T, 3, 0.1, edges, L, 1.0, 0.1, 0.5, 0.05, obs, **kw)


def test_linear_map_matches_dense_solution():
    truth, m = _small_model(use_bone=False)
    A, b = m.linear_system()
    x_dense = np.linalg.lstsq(A.toarray(), b, rcond=None)[0]
    x, _ = map_estimate(m, truth.ravel() + 1.0)
    np.testing.assert_allclose(x.ravel(), x_dense, atol=1e-5)


def test_bone_jacobian_matches_finite_differences():
    truth, m = _small_model()
    x = truth.ravel() + np.random.default_rng(1).normal(0, 0.1, truth.size)
    _, J = m.bone_residual(x)
    num = np.zeros(J.shape)
    for k in range(x.size):
        d = np.zeros_like(x)
        d[k] = 1e-6
        num[:, k] = (m.bone_residual(x + d)[0] - m.bone_residual(x - d)[0]) / 2e-6
    np.testing.assert_allclose(J.toarray(), num, atol=1e-5)


def test_bone_factor_reduces_length_violation():
    truth, with_bone = _small_model(use_bone=True)
    without = Model(**{**with_bone.__dict__, "use_bone": False, "_lin": None})
    x0 = truth + np.random.default_rng(2).normal(0, 0.3, truth.shape)

    def violation(model):
        x, _ = map_estimate(model, x0)
        d = np.linalg.norm(x[:, model.edges[:, 1]] - x[:, model.edges[:, 0]], axis=2)
        return np.abs(d - model.bone_len).mean()

    assert violation(with_bone) < violation(without)


def test_simulator_is_seeded_and_respects_occlusion():
    truth = np.random.default_rng(0).normal(size=(30, 4, 3))
    kw = dict(imu_joints=np.array([1]), sigma_cam=0.1, sigma_imu=0.1, cam_every=1,
              occlusions=[(10, 20, np.array([2]))], dropout=0.0)
    a = simulate(truth, 0.1, rng=np.random.default_rng(5), **kw)
    b = simulate(truth, 0.1, rng=np.random.default_rng(5), **kw)
    np.testing.assert_array_equal(a.cam_y, b.cam_y)
    assert not np.any((a.cam_j == 2) & (a.cam_t >= 10) & (a.cam_t < 20))
