"""Small rigid-transform helpers (4x4 homogeneous matrices, quaternions as x, y, z, w)."""

import numpy as np


def quat_to_mat(x, y, z, w):
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        raise ValueError("zero quaternion")
    s = 2.0 / n
    xx, yy, zz = x * x * s, y * y * s, z * z * s
    xy, xz, yz = x * y * s, x * z * s, y * z * s
    wx, wy, wz = w * x * s, w * y * s, w * z * s
    return np.array([[1 - yy - zz, xy - wz, xz + wy],
                     [xy + wz, 1 - xx - zz, yz - wx],
                     [xz - wy, yz + wx, 1 - xx - yy]])


def mat_to_quat(R):
    """Rotation matrix -> (x, y, z, w) with w >= 0."""
    t = np.trace(R)
    if t > 0:
        s = 2.0 * np.sqrt(t + 1.0)
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k])
        q = [0.0, 0.0, 0.0, 0.0]
        q[i] = 0.25 * s
        q[j] = (R[j, i] + R[i, j]) / s
        q[k] = (R[k, i] + R[i, k]) / s
        q[3] = (R[k, j] - R[j, k]) / s
    q = np.array(q)
    q = q / np.linalg.norm(q)
    return q if q[3] >= 0 else -q


def make(R=None, t=None):
    m = np.eye(4)
    if R is not None:
        m[:3, :3] = R
    if t is not None:
        m[:3, 3] = t
    return m


def inv(m):
    r = m[:3, :3].T
    return make(r, -r @ m[:3, 3])


def yaw_of(m):
    return float(np.arctan2(m[1, 0], m[0, 0]))


def slerp(q0, q1, f):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + f * (q1 - q0)
        return q / np.linalg.norm(q)
    th = np.arccos(np.clip(d, -1, 1))
    return (np.sin((1 - f) * th) * q0 + np.sin(f * th) * q1) / np.sin(th)


def interpolate(m0, m1, f):
    """Interpolate between two rigid transforms: linear translation, spherical rotation."""
    q = slerp(mat_to_quat(m0[:3, :3]), mat_to_quat(m1[:3, :3]), f)
    return make(quat_to_mat(*q), (1 - f) * m0[:3, 3] + f * m1[:3, 3])


def wrap_pi(a):
    return (a + np.pi) % (2 * np.pi) - np.pi
