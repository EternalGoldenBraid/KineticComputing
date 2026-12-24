import numpy as np
import pytest

from kineticcomputing.interface.fuse import Mapping, blend

A = np.array([[0.1, 0.2], [0.5, 0.5], [0.9, 0.3]])
B = A + 0.1
T = np.ones(3, bool)


def test_endpoints_equal_single_camera():
    assert np.allclose(blend(A, B, 0.0, T, T)[0], A)
    assert np.allclose(blend(A, B, 1.0, T, T)[0], B)
    assert np.allclose(blend(A, B, 0.5, T, T)[0], (A + B) / 2)


def test_dropout_falls_back_and_both_missing_is_nan():
    ok_b = np.array([True, False, False])
    ok_a = np.array([True, True, False])
    x, ok = blend(A, B, 0.9, ok_a, ok_b)
    assert np.allclose(x[0], 0.1 * A[0] + 0.9 * B[0])
    assert np.allclose(x[1], A[1])  # b dropped: a, whatever w
    assert np.isnan(x[2]).all() and ok.tolist() == [True, True, False]


def test_nan_input_counts_as_dropout():
    Bn = B.copy()
    Bn[0] = np.nan
    x, ok = blend(A, Bn, 1.0, T, T)
    assert np.allclose(x[0], A[0]) and ok.all()


def test_mapping_identity_json_and_pixel_fit(tmp_path):
    assert np.allclose(Mapping()(A), A)
    px = np.array([[0.9, 0.0, 40.0], [0.0, 0.9, 20.0]])  # fitted in 1000 px units
    m = Mapping.from_pixel_fit(px, 1000)
    assert np.allclose(m(A) * 1000, A * 1000 @ px[:, :2].T + px[:, 2])
    m.save(tmp_path / "f.json")
    assert np.allclose(Mapping.load(tmp_path / "f.json")(A), m(A))
    H = np.array([[0.9, 0.05, 30.0], [0.0, 0.9, 10.0], [1e-5, 0.0, 1.0]])
    mh = Mapping.from_pixel_fit(H, 1000, "homography")
    p = np.c_[A * 1000, np.ones(3)] @ H.T
    assert np.allclose(mh(A) * 1000, p[:, :2] / p[:, 2:3])
    with pytest.raises(ValueError):
        Mapping(np.eye(3), "similarity")
