"""C3: the common yardstick. Pure functions on arrays; no file or model access, so every later component is measured the same way."""

import numpy as np


def slab_agreement(points_lidar, ranges, angle_min, angle_increment, slab_half=0.03, min_range=0.25, tolerance=0.20, beam_subset=None, quantile=0.5):
    """LiDAR-slice agreement of a point cloud with one scan.

    points_lidar: (N, 3) cloud in the LiDAR frame (z = 0 is the scan plane). For every valid beam the cloud range is the median horizontal range of the
    slab points (|z| <= slab_half) whose bearing lies inside the beam's angular bin; ratio = cloud range / LiDAR range.
    Returns dict: n_beams (valid), coverage (valid beams with cloud points), hit_rate (ratio within +-tolerance, over valid beams: a beam without
    cloud points counts as a miss), median_ratio (over covered beams), ratios (per beam, NaN where uncovered), beam_index.
    beam_subset: optional index array; only these beams are evaluated (leave-one-out).
    quantile: which cloud range of the bin is compared (0.5 = median, the default; a low value such as 0.2 compares the FIRST surface, which is what a LiDAR
    returns when the cloud holds several layers along one bearing, as a fused multi-window cloud does)."""
    r = np.asarray(ranges, float)
    valid = np.isfinite(r) & (r >= min_range) & (r < 99.0)
    idx = np.arange(len(r)) if beam_subset is None else np.asarray(beam_subset)
    sel = idx[valid[idx]]
    p = np.asarray(points_lidar, float)
    p = p[np.abs(p[:, 2]) <= slab_half]
    rng_p = np.hypot(p[:, 0], p[:, 1])
    ang = np.arctan2(p[:, 1], p[:, 0])
    bin_of = np.round(((ang - angle_min) % (2 * np.pi)) / angle_increment).astype(int) % int(round(2 * np.pi / angle_increment))
    ratios = np.full(len(sel), np.nan)
    for k, i in enumerate(sel):
        m = bin_of == i
        if m.any():
            ratios[k] = np.quantile(rng_p[m], quantile) / r[i]
    covered = np.isfinite(ratios)
    hit = covered & (np.abs(ratios - 1.0) <= tolerance)
    n = len(sel)
    return {"n_beams": int(n), "coverage": float(covered.sum() / n) if n else float("nan"),
            "hit_rate": float(hit.sum() / n) if n else float("nan"),
            "median_ratio": float(np.median(ratios[covered])) if covered.any() else float("nan"),
            "ratios": ratios, "beam_index": sel}


def floor_stats(points_base, floor_z=-0.01, tol=0.03, band=(-0.30, 0.10)):
    """Floor quality of a cloud in the robot base frame. Floor candidates: points with z inside floor_z + band.
    Returns median and IQR of the candidates' z (offset from floor_z), the fraction of ALL points lower than floor_z - tol, and the candidate count."""
    z = np.asarray(points_base, float)[:, 2]
    cand = z[(z >= floor_z + band[0]) & (z <= floor_z + band[1])]
    if len(cand) == 0:
        return {"n_candidates": 0, "median_offset_m": float("nan"), "iqr_m": float("nan"), "below_floor_fraction": float(np.mean(z < floor_z - tol)) if len(z) else float("nan")}
    q1, med, q3 = np.percentile(cand, [25, 50, 75])
    return {"n_candidates": int(len(cand)), "median_offset_m": float(med - floor_z), "iqr_m": float(q3 - q1),
            "below_floor_fraction": float(np.mean(z < floor_z - tol))}


def ate_se2(est_xy, ref_xy):
    """Absolute trajectory error: RMSE after the best rigid (rotation + translation, no scale) alignment of est onto ref, both (N, 2) with matching rows."""
    a, b = np.asarray(est_xy, float), np.asarray(ref_xy, float)
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    R = vt.T @ np.diag([1.0, d]) @ u.T
    res = (a - ca) @ R.T + cb - b
    return float(np.sqrt(np.mean(np.sum(res ** 2, axis=1))))


def loo_split(n, fit_fraction=0.5, seed=0, block=1):
    """Leave-one-out style split: returns (fit_idx, eval_idx), disjoint, together covering range(n). block > 1 keeps runs of neighbouring indices together
    (neighbouring views see the same walls, so a block split leaks less than a random one)."""
    rng = np.random.default_rng(seed)
    blocks = np.arange(0, n, block)
    rng.shuffle(blocks)
    k = int(round(fit_fraction * len(blocks)))
    fit = np.sort(np.concatenate([np.arange(b, min(b + block, n)) for b in blocks[:k]])) if k else np.array([], int)
    ev = np.sort(np.concatenate([np.arange(b, min(b + block, n)) for b in blocks[k:]])) if k < len(blocks) else np.array([], int)
    return fit, ev


def bootstrap_ci(values, stat=np.mean, n=1000, seed=0, level=0.95):
    """Percentile bootstrap confidence interval of stat(values). Returns (estimate, low, high)."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    s = np.array([stat(v[rng.integers(0, len(v), len(v))]) for _ in range(n)])
    lo, hi = np.percentile(s, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return float(stat(v)), float(lo), float(hi)
