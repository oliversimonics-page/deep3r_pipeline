"""C6b: LiDAR-refined relative poses inside a window. Wheel odometry misjudges distance (measured +9..10 % on the 2026-11-25 recordings); 2D scan matching
between neighbouring keyframes measures the motion directly. Local accuracy is all the pose-based scale needs: drift over a 10 s window is negligible.
All poses are planar (3x3 homogeneous: x, y, yaw) in the base frame, the LiDAR sits at the base origin."""

import numpy as np


def scan_xy(ranges, angle_min, angle_increment, rmin=0.25, rmax=6.0):
    r = np.asarray(ranges, float)
    a = angle_min + np.arange(len(r)) * angle_increment
    ok = np.isfinite(r) & (r > rmin) & (r < rmax)
    return np.c_[r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])]


def icp2d(src, dst, T0, iters=30, reject=0.25, max_gap=0.5):
    """Rigid 2D point-to-line ICP: T (3x3) with T @ src ~ dst, started at T0. The surface normal at the nearest dst point comes from its two scan neighbours
    (point-to-point ICP is biased on sparse scans); neighbours further apart than max_gap (a jump between objects) are ignored.
    Returns (T, rms of the point-to-line residuals of the inliers, inlier fraction)."""
    T = np.array(T0, float)
    dst = np.asarray(dst, float)
    nd = len(dst)
    tang = dst[np.minimum(np.arange(nd) + 1, nd - 1)] - dst[np.maximum(np.arange(nd) - 1, 0)]
    tl = np.linalg.norm(tang, axis=1)
    normal = np.c_[-tang[:, 1], tang[:, 0]] / np.maximum(tl, 1e-9)[:, None]
    good_n = (tl > 1e-6) & (tl < max_gap)

    def residuals(Tc):
        p = src @ Tc[:2, :2].T + Tc[:2, 2]
        d2 = ((p[:, None, :] - dst[None, :, :]) ** 2).sum(-1)
        j = d2.argmin(1)
        dist = np.sqrt(d2[np.arange(len(p)), j])
        m = (dist < reject) & good_n[j]
        r = np.einsum("ij,ij->i", p - dst[j], normal[j])
        return p, j, m, r

    for _ in range(iters):
        p, j, m, r = residuals(T)
        if m.sum() < 20:
            return T, np.inf, 0.0
        nj = normal[j[m]]
        A = np.c_[p[m, 0] * nj[:, 1] - p[m, 1] * nj[:, 0], nj[:, 0], nj[:, 1]]
        x = np.linalg.lstsq(A, -r[m], rcond=None)[0]
        c, s_ = np.cos(x[0]), np.sin(x[0])
        dT = np.eye(3)
        dT[:2, :2], dT[:2, 2] = [[c, -s_], [s_, c]], x[1:]
        T = dT @ T
    p, j, m, r = residuals(T)
    return T, (float(np.sqrt(np.mean(r[m] ** 2))) if m.any() else np.inf), float(m.mean())


def refine_chain(scans, T_odom, stride=4, rms_max=0.05, inlier_min=0.5, default_factor=1.0):
    """scans: list of (ranges, angle_min, angle_increment); T_odom: list of planar 3x3 odometry poses (same frames). The chain uses every `stride`-th frame.
    For each consecutive chain pair the relative motion is measured by ICP (initialised with the odometry); a pair whose ICP is poor (rms > rms_max or
    inlier fraction < inlier_min) takes the odometry motion with its translation scaled by the window's factor k = sum |ICP step| / sum |odometry step|
    of the accepted pairs (default_factor if none). Returns dict: indices, poses (3x3 per chain frame, starting at T_odom[0]), accepted flags, factor k."""
    n = len(T_odom)
    idx = list(range(0, n, stride))
    xy = [scan_xy(*s) for s in scans]
    rel_odom, rel_icp, ok = [], [], []
    for a, b in zip(idx[:-1], idx[1:]):
        Tr = np.linalg.inv(T_odom[a]) @ T_odom[b]
        Ti, rms, inl = icp2d(xy[b], xy[a], Tr)
        good = bool(np.isfinite(rms) and rms <= rms_max and inl >= inlier_min)
        rel_odom.append(Tr)
        rel_icp.append(Ti)
        ok.append(good)
    so = sum(np.hypot(*Tr[:2, 2]) for Tr, g in zip(rel_odom, ok) if g)
    si = sum(np.hypot(*Ti[:2, 2]) for Ti, g in zip(rel_icp, ok) if g)
    k = float(si / so) if so > 1e-6 else float(default_factor)
    poses = [np.array(T_odom[0], float)]
    for Tr, Ti, g in zip(rel_odom, rel_icp, ok):
        step = Ti if g else _scaled(Tr, k)
        poses.append(poses[-1] @ step)
    return {"indices": idx, "poses": poses, "accepted": ok, "factor": k}


def _scaled(T, k):
    out = np.array(T, float)
    out[:2, 2] *= k
    return out


def planar_to_4x4(T3, z=0.0):
    T = np.eye(4)
    T[:2, :2], T[:2, 3], T[2, 3] = T3[:2, :2], T3[:2, 2], z
    return T


def planar_of(T4):
    T = np.eye(3)
    T[:2, :2], T[:2, 2] = T4[:2, :2], T4[:2, 3]
    return T
