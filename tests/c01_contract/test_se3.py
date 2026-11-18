import numpy as np

from d3p.common import se3


def rot(axis, a):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def test_quaternion_matrix_roundtrip_for_many_rotations():
    r = np.random.default_rng(0)
    for _ in range(200):
        R = rot(r.normal(size=3), r.uniform(-np.pi, np.pi))
        R2 = se3.quat_to_mat(*se3.mat_to_quat(R))
        assert np.allclose(R, R2, atol=1e-9)


def test_rotation_by_180_degrees_is_handled():
    R = rot([1, 0, 0], np.pi)
    assert np.allclose(se3.quat_to_mat(*se3.mat_to_quat(R)), R, atol=1e-9)


def test_inverse():
    m = se3.make(rot([0.3, 1, 0.2], 0.7), [1, 2, 3])
    assert np.allclose(m @ se3.inv(m), np.eye(4), atol=1e-12)


def test_interpolation_endpoints_and_midpoint():
    a = se3.make(rot([0, 0, 1], 0.0), [0, 0, 0])
    b = se3.make(rot([0, 0, 1], 1.0), [2, 0, 0])
    assert np.allclose(se3.interpolate(a, b, 0.0), a) and np.allclose(se3.interpolate(a, b, 1.0), b)
    mid = se3.interpolate(a, b, 0.5)
    assert np.allclose(mid[:3, 3], [1, 0, 0]) and np.isclose(se3.yaw_of(mid), 0.5)


def test_wrap_pi():
    assert np.isclose(se3.wrap_pi(3 * np.pi / 2), -np.pi / 2) and np.isclose(se3.wrap_pi(-0.2), -0.2)
