"""C8: the LiDAR stripe. For one view (image + scan + VGGT-Omega depth) every usable LiDAR return is paired with the model depth in the same direction.
A pair is (z_lidar, depth): z_lidar is the distance of the LiDAR point along the camera's optical axis (metres), depth the model's z-depth at the pixel the point
projects to (model units). Their ratio is the stripe scale of that point. The scan is paired to the image by the sector time already in C1; no robot pose is used."""

import numpy as np

STAGES = ("beams", "range", "front", "in_image", "depth_valid", "confident", "no_edge")


def depth_edge_mask(depth, rel_grad=0.10, dilate_px=5):
    """True where the model depth is unreliable for a comparison: non-finite, or within dilate_px of a pixel whose relative depth change per pixel exceeds rel_grad."""
    d = np.asarray(depth, np.float32)
    gy, gx = np.gradient(d)
    with np.errstate(invalid="ignore", divide="ignore"):
        g = np.hypot(gx, gy) / np.maximum(d, 1e-6)
    bad = ~np.isfinite(g) | (g > rel_grad) | ~(d > 0)
    out = np.pad(bad, dilate_px)
    for ax in (0, 1):
        acc = out.copy()
        for s in range(1, dilate_px + 1):
            acc |= np.roll(out, s, ax) | np.roll(out, -s, ax)
        out = acc
    return out[dilate_px:-dilate_px, dilate_px:-dilate_px]


def _median3(a, vi, ui):
    """Median of the 3x3 neighbourhood of each (v, u) pixel."""
    H, W = a.shape
    stack = [a[np.clip(vi + dv, 0, H - 1), np.clip(ui + du, 0, W - 1)] for dv in (-1, 0, 1) for du in (-1, 0, 1)]
    return np.median(np.stack(stack), axis=0)


def _patch_spread(a, vi, ui, h=2):
    """Relative range (max - min) / median of the (2h+1)^2 depth neighbourhood of each (v, u): a flat surface gives a small value, a depth step or a texture-less hole a large one."""
    H, W = a.shape
    stack = np.stack([a[np.clip(vi + dv, 0, H - 1), np.clip(ui + du, 0, W - 1)] for dv in range(-h, h + 1) for du in range(-h, h + 1)])
    with np.errstate(invalid="ignore", divide="ignore"):
        return (stack.max(axis=0) - stack.min(axis=0)) / np.maximum(np.median(stack, axis=0), 1e-6)


def view_pairs(ranges, angle_min, angle_increment, T_base_optical, depth, conf, K, lidar_z, p, conf_threshold, edge_mask=None):
    """Usable (LiDAR, model) pairs of one view.
    ranges/angle_min/angle_increment: the scan (LiDAR at the base origin, plane at height lidar_z in the base frame); T_base_optical (4x4): camera optical frame in the base frame,
    already corrected by the camera delta; depth (H,W) and conf (H,W): the model's depth map and confidence; K (3x3): the model's intrinsics for this depth map;
    p: the 'stripe' section of the config; conf_threshold: absolute confidence cut (the window's quantile); edge_mask: precomputed depth_edge_mask or None.
    Returns dict: beam (indices), z_lidar, depth, ratio, range_m, u, v (depth-map pixels), counts (survivors after each stage, STAGES order), and cand: ALL candidates that reach
    a valid depth (before the confidence and edge filters) with their features (beam, z_lidar, depth, ratio, range_m, u, v, conf, edge, patch, kept) for the filter analysis."""
    r = np.asarray(ranges, float)
    n = len(r)
    a = angle_min + np.arange(n) * angle_increment
    counts = [n]
    ok = np.isfinite(r) & (r >= p["min_range_m"]) & (r <= p["max_range_m"])
    counts.append(int(ok.sum()))
    beam = np.flatnonzero(ok)
    P = np.c_[r[beam] * np.cos(a[beam]), r[beam] * np.sin(a[beam]), np.full(len(beam), lidar_z), np.ones(len(beam))]
    Xc = (np.linalg.inv(T_base_optical) @ P.T).T[:, :3]
    front = Xc[:, 2] > 0.1
    beam, Xc = beam[front], Xc[front]
    counts.append(len(beam))
    H, W = depth.shape
    u = K[0, 0] * Xc[:, 0] / Xc[:, 2] + K[0, 2]
    v = K[1, 1] * Xc[:, 1] / Xc[:, 2] + K[1, 2]
    m = p["margin_px"]
    inside = (u >= m) & (u <= W - 1 - m) & (v >= m) & (v <= H - 1 - m)
    beam, Xc, u, v = beam[inside], Xc[inside], u[inside], v[inside]
    counts.append(len(beam))
    ui, vi = np.round(u).astype(int), np.round(v).astype(int)
    d = _median3(np.asarray(depth, np.float32), vi, ui)
    dv = np.isfinite(d) & (d > 0)
    beam, Xc, u, v, ui, vi, d = beam[dv], Xc[dv], u[dv], v[dv], ui[dv], vi[dv], d[dv]
    counts.append(len(beam))
    cf = np.asarray(conf, np.float32)[vi, ui]
    em = depth_edge_mask(depth, p["edge_rel_grad"], p["edge_dilate_px"]) if edge_mask is None else edge_mask
    edge = em[vi, ui]
    patch = _patch_spread(np.asarray(depth, np.float32), vi, ui)
    keep = (cf >= conf_threshold) & ~edge
    cand = {"beam": beam, "z_lidar": Xc[:, 2], "depth": d.astype(float), "ratio": Xc[:, 2] / d, "range_m": r[beam], "u": u, "v": v, "conf": cf, "edge": edge, "patch": patch, "kept": keep}
    cok = cf >= conf_threshold
    counts.append(int(cok.sum()))
    counts.append(int(keep.sum()))
    beam, Xc, u, v, d = beam[keep], Xc[keep], u[keep], v[keep], d[keep]
    return {"beam": beam, "z_lidar": Xc[:, 2], "depth": d.astype(float), "ratio": Xc[:, 2] / d, "range_m": r[beam], "u": u, "v": v, "counts": counts, "cand": cand}


def view_quality(pairs, p):
    """Quality flags of a view: number of usable pairs, whether it reaches min_pairs_view, and the spread of its LiDAR distances (max / min)."""
    n = len(pairs["beam"])
    spread = float(pairs["z_lidar"].max() / pairs["z_lidar"].min()) if n else float("nan")
    return {"usable": int(n), "weak": bool(n < p["min_pairs_view"]), "range_spread": spread}
