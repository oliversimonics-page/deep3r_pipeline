"""C10, baseline 4: per-image affine fit of a relative-depth network (Depth Anything) to the LiDAR stripe, then metric points placed with the robot pose.
The network gives relative inverse depth (disparity); the stripe gives z_lidar (metres along the optical axis) at the projected pixels. Fit: 1 / z = a * d + b (mode 'disparity')
or z = a * d + b (mode 'depth'), by a robust line fit (median-based, MAD-gated). No window, no model pose: every image is scaled on its own, which is exactly what this baseline tests."""

import numpy as np


def robust_line(x, y, gate=3.0, iters=3, seed=0, max_pairs=4000):
    """Theil-Sen line y = a x + b followed by MAD-gated refits. Returns (a, b, inlier mask) or None for fewer than 8 points or a degenerate x."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    if n < 8:
        return None
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, n, max_pairs), rng.integers(0, n, max_pairs)
    dx = x[i] - x[j]
    ok = np.abs(dx) > 1e-9 * max(np.ptp(x), 1e-12)
    if ok.sum() < 8:
        return None
    a = float(np.median((y[i] - y[j])[ok] / dx[ok]))
    b = float(np.median(y - a * x))
    inl = np.ones(n, bool)
    for _ in range(iters):
        r = y - (a * x + b)
        sig = max(1.4826 * float(np.median(np.abs(r[inl] - np.median(r[inl])))), 1e-9)
        inl = np.abs(r) <= gate * sig
        if inl.sum() < 8 or np.ptp(x[inl]) <= 0:
            break
        A = np.c_[x[inl], np.ones(inl.sum())]
        a, b = (float(v) for v in np.linalg.lstsq(A, y[inl], rcond=None)[0])
    return a, b, inl


def fit_view(z_lidar, pred, mode="disparity", min_pairs=15, min_spread=1.3):
    """Affine fit of one view. z_lidar, pred: the pairs (metres, network values). mode: 'disparity' or 'depth'. Returns dict (a, b, n, valid, reason); invalid when too few pairs,
    when the LiDAR distances do not spread (p95 / p5 < min_spread: the line is not determined by a flat stripe) or when the fit is not monotone (a <= 0)."""
    z, p = np.asarray(z_lidar, float), np.asarray(pred, float)
    out = {"a": None, "b": None, "n": int(len(z)), "valid": False, "reason": None}
    if len(z) < min_pairs:
        out["reason"] = f"{len(z)} pairs < {min_pairs}"
        return out
    spread = float(np.percentile(z, 95) / max(np.percentile(z, 5), 1e-9))
    if spread < min_spread:
        out["reason"] = f"range spread {spread:.2f} < {min_spread}"
        return out
    f = robust_line(p, 1.0 / z if mode == "disparity" else z)
    if f is None or f[0] <= 0:
        out["reason"] = "degenerate or non-monotone fit"
        return out
    out.update({"a": f[0], "b": f[1], "valid": True})
    return out


def metric_depth(pred, fit, mode="disparity", min_z=0.05):
    """Metric z-depth map from the network map and its fit (NaN where the fitted disparity is not positive or z < min_z)."""
    q = fit["a"] * np.asarray(pred, float) + fit["b"]
    with np.errstate(divide="ignore", invalid="ignore"):
        z = 1.0 / q if mode == "disparity" else q
    return np.where(np.isfinite(z) & (z > min_z), z, np.nan)


def view_points(z, K, T_map_cam, step=4, max_range_m=3.0, min_range_m=0.25):
    """Map-frame points of a metric z-depth map (every step-th pixel) within [min_range_m, max_range_m] of the camera. K: 3x3 of the depth map; T_map_cam: 4x4 camera-to-map."""
    H, W = z.shape
    v, u = np.mgrid[0:H:step, 0:W:step]
    d = z[v, u].reshape(-1)
    pix = np.stack([u.reshape(-1), v.reshape(-1), np.ones(u.size)], 1).astype(float)
    m = np.isfinite(d)
    Xc = (pix[m] @ np.linalg.inv(K).T) * d[m, None]
    r = np.linalg.norm(Xc, axis=1)
    k = (r >= min_range_m) & (r <= max_range_m)
    return (T_map_cam @ np.c_[Xc[k], np.ones(k.sum())].T).T[:, :3]
