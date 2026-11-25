"""C7: window placement and point filtering. Puts the points of a VGGT-Omega window into the map frame with the window's Sim(3), keeps only trusted points
(confidence, range) and resolves the overlaps between windows by an owner rule. Pure numpy."""

import numpy as np


def frame_owners(windows):
    """Owner window of every keyframe. windows: list of dicts with 'id', 'frame_indices' (absolute keyframe indices) and 'valid'.
    A keyframe that lies in several valid windows belongs to the one whose centre is closest to it (distance of the keyframe's position inside the window to
    (n - 1) / 2, in keyframes); ties go to the lower window id. Keyframes that lie only in invalid windows have no owner. Returns {frame index: window id}."""
    best = {}
    for w in sorted(windows, key=lambda w: w["id"]):
        if not w["valid"]:
            continue
        n = len(w["frame_indices"])
        for pos, f in enumerate(w["frame_indices"]):
            d = abs(pos - (n - 1) / 2.0)
            if f not in best or d < best[f][0] - 1e-12:
                best[f] = (d, w["id"])
    return {f: wid for f, (d, wid) in best.items()}


def window_points(depth, conf, K, c2w, sim3, frame_ids, keep_frames, conf_quantile=0.30, max_range_m=3.0, min_range_m=0.25, step=4):
    """Map-frame points of the kept frames of one window.
    depth (S,H,W), conf (S,H,W), K (S,3,3), c2w (S,4,4) in the model frame; sim3 = (s, R, t) with p_map = s R p_model + t; frame_ids: absolute index of each of the S frames;
    keep_frames: set of absolute indices to output (the frames this window owns). The confidence threshold is the `conf_quantile` of all valid pixels of the WINDOW
    (so it does not depend on which frames are kept); a point is kept if its distance from its camera (in metres: s * model distance) lies in [min_range_m, max_range_m].
    Returns dict: points (N,3) float64 map frame, frame (N,) absolute frame index, range_m (N,), uv (N,2) int16 pixel (u, v) in the depth map (for colouring)."""
    s, R, t = sim3
    d32, c32 = np.asarray(depth, np.float32), np.asarray(conf, np.float32)
    S, H, W = d32.shape
    valid = np.isfinite(d32) & (d32 > 0)
    thr = float(np.quantile(c32[valid], conf_quantile)) if valid.any() else np.inf
    v, u = np.mgrid[0:H:step, 0:W:step]
    pix = np.stack([u.reshape(-1), v.reshape(-1), np.ones(u.size)], 1).astype(np.float64)
    pts, fr, rr, uvs = [], [], [], []
    for k in range(S):
        if frame_ids[k] not in keep_frames:
            continue
        d, cf = d32[k][v, u].reshape(-1), c32[k][v, u].reshape(-1)
        m = np.isfinite(d) & (d > 0) & (cf >= thr)
        Xc = (pix[m] @ np.linalg.inv(K[k]).T) * d[m, None]
        r = s * np.linalg.norm(Xc, axis=1)
        m2 = (r >= min_range_m) & (r <= max_range_m)
        Xw = (c2w[k] @ np.c_[Xc[m2], np.ones(m2.sum())].T).T[:, :3]
        pts.append(s * Xw @ R.T + t)
        fr.append(np.full(m2.sum(), frame_ids[k]))
        rr.append(r[m2])
        uvs.append(pix[m][m2][:, :2].astype(np.int16))
    if not pts:
        return {"points": np.zeros((0, 3)), "frame": np.zeros(0, int), "range_m": np.zeros(0), "uv": np.zeros((0, 2), np.int16)}
    return {"points": np.concatenate(pts), "frame": np.concatenate(fr), "range_m": np.concatenate(rr), "uv": np.concatenate(uvs)}
