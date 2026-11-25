"""C3 baselines 1-3: three ways to put a window's model cloud into the map frame. Each returns the Sim(3) (s, R, t) with p_map = s R p_model + t.
1. model scale: s = 1 (the model's own units); R and t from the pose fit's rotation and a centroid alignment of the camera centres.
2. floor scale: s from the camera height over the floor plane (per frame, median over the window); R as in 1, t by centroid alignment.
3. pose scale (C6): the full pose-based Sim(3).
All three share the same rotation R, so they differ only in the scale (and the translation that follows from it); this isolates the scale question."""

import numpy as np

from d3p.c06_pose_scale import fit_sim3


def unproject_window(depth, conf, K, c2w, step=4, conf_q=0.30, depth_q=0.99):
    """Model-frame points of a window (every `step`-th pixel in both directions) and per-frame camera-frame points of the lower image part
    (for the floor baseline). Returns (world (N,3), frame_of_point (N,), cam_lower list of (M,3))."""
    S, H, W = depth.shape
    d32 = depth.astype(np.float32)
    ok_all = np.isfinite(d32) & (d32 > 0)
    thr_c = np.quantile(conf.astype(np.float32)[ok_all], conf_q)
    thr_d = np.quantile(d32[ok_all], depth_q)
    v, u = np.mgrid[0:H:step, 0:W:step]
    vl, ul = np.mgrid[int(0.6 * H):H:3, 0:W:3]
    world, fid, lower = [], [], []
    for k in range(S):
        Ki = np.linalg.inv(K[k])
        for (vv, uu, keep) in ((v, u, True), (vl, ul, False)):
            d = d32[k][vv, uu].reshape(-1)
            cf = conf[k][vv, uu].astype(np.float32).reshape(-1)
            m = np.isfinite(d) & (d > 0) & (d <= thr_d) & (cf >= thr_c)
            pix = np.stack([uu.reshape(-1)[m], vv.reshape(-1)[m], np.ones(m.sum())], 1).astype(np.float64)
            cam = (pix @ Ki.T) * d[m, None]
            if keep:
                world.append((c2w[k] @ np.c_[cam, np.ones(len(cam))].T).T[:, :3])
                fid.append(np.full(len(cam), k))
            else:
                lower.append(cam)
    return np.concatenate(world), np.concatenate(fid), lower


def fit_plane_ransac(pts, rng, iters=200, rel_thresh=0.03):
    """Dominant plane of a point set: returns (unit normal, offset d with n.p = d, inlier fraction). Threshold relative to the median depth (scale-free)."""
    if len(pts) < 50:
        return None
    thr = rel_thresh * float(np.median(np.linalg.norm(pts, axis=1)))
    best, bn, bd = 0, None, None
    for _ in range(iters):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        n /= nn
        d = float(n @ a)
        cnt = int(np.sum(np.abs(pts @ n - d) < thr))
        if cnt > best:
            best, bn, bd = cnt, n, d
    if bn is None:
        return None
    inl = np.abs(pts @ bn - bd) < thr
    c = pts[inl].mean(0)
    n = np.linalg.eigh(np.cov((pts[inl] - c).T))[1][:, 0]                         # least-squares normal: eigenvector of the smallest eigenvalue (3x3, not a full SVD)
    d = float(n @ c)
    return n, d, float(inl.mean())


def floor_scale(cam_lower, heights, expected_normals, seed=0, min_inliers=0.30, max_angle_deg=20.0):
    """Scale from the camera height over the floor, per window: per frame, scale_k = camera height / model distance of the camera to the floor plane;
    the window scale is the median of the accepted frames. cam_lower: per-frame camera-frame points of the lower image part; heights: camera height
    over the floor in metres per frame; expected_normals: expected floor normal per frame in the camera frame (pointing up).
    Returns (scale or None, number of accepted frames)."""
    rng = np.random.default_rng(seed)
    ss = []
    for pts, h, ne in zip(cam_lower, heights, expected_normals):
        pl = fit_plane_ransac(pts, rng)
        if pl is None:
            continue
        n, d, frac = pl
        if n @ ne < 0:
            n, d = -n, -d
        if frac < min_inliers or np.degrees(np.arccos(np.clip(n @ ne, -1, 1))) > max_angle_deg or d >= 0:
            continue                                                                  # plane n.p = d with the camera at the origin: floor lies below, d < 0
        ss.append(h / abs(d))
    return (float(np.median(ss)), len(ss)) if ss else (None, 0)


def _rotation_and_centroid(model_c2w, robot_c2w, min_spread):
    out = fit_sim3(model_c2w, robot_c2w, min_spread=0.0)
    full = fit_sim3(model_c2w, robot_c2w, min_spread=min_spread)                     # the gate applies to baseline 3 only
    return out["R"], np.asarray(robot_c2w)[:, :3, 3].mean(0), np.asarray(model_c2w)[:, :3, 3].mean(0), full


def sim3_variants(model_c2w, robot_c2w, s_floor, min_spread=0.10):
    """Sim(3) of the three baselines (None where a baseline has no scale). Returns dict name -> (s, R, t) or None."""
    R, cr, cm, full = _rotation_and_centroid(model_c2w, robot_c2w, min_spread)
    place = lambda s: (s, R, cr - s * R @ cm)                                     # noqa: E731
    res = {"1_model_scale": place(1.0), "2_floor_scale": place(s_floor) if s_floor else None,
           "3_pose_scale": (full["s_A"], full["R"], full["t"]) if full["valid"] else None}
    return res
