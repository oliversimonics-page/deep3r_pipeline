"""C9: scale B. One scale per window from all LiDAR/model-depth pairs of its views, without an offset: the median of the ratios z_lidar / depth after a MAD gate.
Uncertainty by a bootstrap over VIEWS (pairs of one view share the same surfaces, so the view is the independent unit). A leave-one-out evaluation splits the views."""

import numpy as np

from d3p.c03_evaluation.metrics import loo_split


def _robust_center(q, gate):
    m = float(np.median(q))
    sig = max(1.4826 * float(np.median(np.abs(q - m))), 0.01 * abs(m))
    inl = np.abs(q - m) <= gate * sig
    return float(np.median(q[inl])), inl, sig


def theil_sen_with_offset(z, d, max_pairs=4000, seed=0):
    """Diagnostic only: Theil-Sen line z = slope * d + offset through the pairs (median of pairwise slopes). A large offset means the ratio model is wrong."""
    rng = np.random.default_rng(seed)
    n = len(z)
    if n < 3:
        return float("nan"), float("nan")
    i, j = rng.integers(0, n, max_pairs), rng.integers(0, n, max_pairs)
    dd = d[i] - d[j]
    ok = np.abs(dd) > 1e-9 * max(np.max(np.abs(d)), 1e-12)
    if ok.sum() < 3:
        return float("nan"), float("nan")
    slope = float(np.median((z[i] - z[j])[ok] / dd[ok]))
    return slope, float(np.median(z - slope * d))


def stripe_scale(views, p, seed=0):
    """views: list of dicts with 'z_lidar', 'depth', 'ratio' arrays (one dict per view of the window, from C8). p: the 'stripe' config section.
    Returns dict: s_B (None if invalid), valid, reason, n_pairs, n_inliers, inlier_fraction, n_views (with an inlier), se_rel (bootstrap over views), mad_rel (scatter of the inlier ratios),
    range_spread (p95/p5 of z_lidar), narrow (flag), s_B_unvalidated, theil_sen_slope, theil_sen_offset_m."""
    q = np.concatenate([np.asarray(v["ratio"], float) for v in views]) if views else np.zeros(0)
    z = np.concatenate([np.asarray(v["z_lidar"], float) for v in views]) if views else np.zeros(0)
    d = np.concatenate([np.asarray(v["depth"], float) for v in views]) if views else np.zeros(0)
    vid = np.concatenate([np.full(len(v["ratio"]), k) for k, v in enumerate(views)]) if views else np.zeros(0, int)
    out = {"s_B": None, "valid": False, "reason": None, "n_pairs": int(len(q)), "n_inliers": 0, "inlier_fraction": None, "n_views": 0, "se_rel": None, "mad_rel": None,
           "range_spread": None, "narrow": None, "s_B_unvalidated": None, "theil_sen_slope": None, "theil_sen_offset_m": None}
    if len(q) < 3:
        out["reason"] = f"{len(q)} pairs"
        return out
    s, inl, sig = _robust_center(q, p["mad_gate"])
    out.update({"s_B_unvalidated": s, "n_inliers": int(inl.sum()), "inlier_fraction": float(inl.mean()), "mad_rel": float(sig / abs(s)),
                "n_views": int(len(np.unique(vid[inl]))), "range_spread": float(np.percentile(z[inl], 95) / max(np.percentile(z[inl], 5), 1e-9))})
    out["narrow"] = bool(out["range_spread"] < p["narrow_spread"])
    out["theil_sen_slope"], out["theil_sen_offset_m"] = theil_sen_with_offset(z[inl], d[inl], seed=seed)
    rng = np.random.default_rng(seed)
    ids = np.unique(vid)
    boots = []
    for _ in range(p["bootstrap_n"]):
        pick = rng.choice(ids, len(ids), replace=True)
        qq = np.concatenate([q[vid == k] for k in pick])
        boots.append(_robust_center(qq, p["mad_gate"])[0])
    out["se_rel"] = float(np.std(boots) / abs(s))
    problems = []
    if len(q) < p["min_pairs_window"]:
        problems.append(f"{len(q)} pairs < {p['min_pairs_window']}")
    if out["n_views"] < p["min_views_window"]:
        problems.append(f"{out['n_views']} views < {p['min_views_window']}")
    if out["inlier_fraction"] < p["min_inlier_fraction"]:
        problems.append(f"inlier share {out['inlier_fraction']:.2f} < {p['min_inlier_fraction']}")
    if out["se_rel"] > p["max_se_rel"]:
        problems.append(f"standard error {out['se_rel']:.3f} > {p['max_se_rel']}")
    if problems:
        out["reason"] = "; ".join(problems)
        return out
    out.update({"s_B": s, "valid": True})
    return out


def leave_one_out(views, p, splits=20, seed=0, block=4):
    """Split the views of a window into two disjoint halves (blocks of neighbouring views stay together), estimate the scale on one half and compare it with the
    robust median ratio of the other half. Limit: the halves are random view blocks, so it measures noise-level inconsistency (the part of the error that
    depends on WHICH views are used); a window that mixes two scales gives the same mixture in both halves, which only the within-window scatter (mad_rel) reveals. Returns dict: errors (relative, signed, one per split), median_abs_error, n_splits_used."""
    n = len(views)
    errs = []
    for k in range(splits):
        fit, ev = loo_split(n, 0.5, seed=seed + k, block=block)
        if len(fit) == 0 or len(ev) == 0:
            continue
        a = stripe_scale([views[i] for i in fit], {**p, "min_pairs_window": 3, "min_views_window": 1, "max_se_rel": 1e9, "min_inlier_fraction": 0.0, "bootstrap_n": 1})
        qe = np.concatenate([np.asarray(views[i]["ratio"], float) for i in ev])
        if a["s_B_unvalidated"] is None or len(qe) < 3:
            continue
        errs.append(_robust_center(qe, p["mad_gate"])[0] / a["s_B_unvalidated"] - 1.0)
    errs = np.array(errs)
    return {"errors": errs, "median_abs_error": float(np.median(np.abs(errs))) if len(errs) else float("nan"), "n_splits_used": int(len(errs))}
