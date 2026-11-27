"""C12: slice-to-map registration. The 2D map is the set of scan endpoints (map frame, SLAM poses) rasterised into a truncated distance field; the slice of a window's cloud (points within
the slab around the LiDAR plane, xy only) is moved onto the map walls by a similarity in the plane about the slice centroid: yaw, shift and (optionally, `fit_scale`) a scale with a prior. By default the scale is FIXED at the selector's value: with thousands of correlated slice points the data outweigh any prior, and furniture
along the walls pulled a free scale by +4 % in a synthetic test. Gauss-Newton with a robust (Tukey-like) weight; priors on every parameter keep directions the walls do not constrain (the direction along a single wall) at zero.
A registration is accepted only if the fit is good and the change is small; otherwise the window keeps its placement."""

import cv2
import numpy as np


class DistanceField:
    def __init__(self, points_xy, res=0.02, max_dist=0.30, margin=1.0):
        pts = np.asarray(points_xy, float)
        self.res, self.max_dist = res, max_dist
        self.origin = pts.min(axis=0) - margin
        shape = np.ceil((pts.max(axis=0) + margin - self.origin) / res).astype(int) + 1
        grid = np.full((shape[1], shape[0]), 255, np.uint8)
        ij = np.floor((pts - self.origin) / res).astype(int)
        grid[ij[:, 1], ij[:, 0]] = 0
        self.dist = np.minimum(cv2.distanceTransform(grid, cv2.DIST_L2, 5) * res, max_dist).astype(np.float32)
        self.gy, self.gx = np.gradient(self.dist, res)

    def _bilinear(self, a, xy):
        f = (np.asarray(xy) - self.origin) / self.res
        H, W = a.shape
        x0 = np.clip(np.floor(f[:, 0]).astype(int), 0, W - 2)
        y0 = np.clip(np.floor(f[:, 1]).astype(int), 0, H - 2)
        fx, fy = np.clip(f[:, 0] - x0, 0, 1), np.clip(f[:, 1] - y0, 0, 1)
        return (a[y0, x0] * (1 - fx) * (1 - fy) + a[y0, x0 + 1] * fx * (1 - fy) + a[y0 + 1, x0] * (1 - fx) * fy + a[y0 + 1, x0 + 1] * fx * fy)

    def lookup(self, xy):
        """Distance to the nearest map point (truncated at max_dist) and its gradient (dx, dy), at the points xy (N,2). Outside the grid: max_dist and zero gradient."""
        xy = np.asarray(xy, float)
        d = self._bilinear(self.dist, xy)
        g = np.stack([self._bilinear(self.gx, xy), self._bilinear(self.gy, xy)], 1)
        f = (xy - self.origin) / self.res
        out = (f[:, 0] < 0) | (f[:, 1] < 0) | (f[:, 0] > self.dist.shape[1] - 1) | (f[:, 1] > self.dist.shape[0] - 1)
        d, g[out] = np.where(out, self.max_dist, d), 0.0
        return d, g


def _apply(xy, c, th, t, dl):
    s = np.exp(dl)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return c + s * (xy - c) @ R.T + t


def register_slice(slice_xy, field, p):
    """slice_xy: (N,2) slice points in the map frame; field: DistanceField of the map; p: the 'slice_register' config section.
    Returns dict: accepted, reason, theta_deg, shift_m (2,), scale_change_rel, centre (2,), rms_before_m / rms_after_m (inliers within 10 cm), inlier_fraction_before / _after, n_points, condition (of the
    information matrix without priors: large = poorly constrained)."""
    xy = np.asarray(slice_xy, float)
    n = len(xy)
    out = {"accepted": False, "reason": None, "theta_deg": 0.0, "shift_m": np.zeros(2), "scale_change_rel": 0.0, "n_points": int(n), "centre": None, "rms_before_m": None, "rms_after_m": None,
           "inlier_fraction_before": None, "inlier_fraction_after": None, "condition": None}
    if n < p["min_points"]:
        out["reason"] = f"{n} slice points < {p['min_points']}"
        return out
    c = xy.mean(axis=0)
    out["centre"] = c
    w_prior = np.array([1 / np.radians(p["sigma_theta_deg"]), 1 / p["sigma_t_m"], 1 / p["sigma_t_m"], 1 / p["sigma_scale_rel"] if p["fit_scale"] else 1e9])
    x = np.zeros(4)                                              # theta, tx, ty, log scale
    cut = 0.10

    def stats(q):
        d, _ = field.lookup(q)
        inl = d < cut
        return (float(np.sqrt(np.mean(d[inl] ** 2))) if inl.any() else float("nan")), float(inl.mean())

    out["rms_before_m"], out["inlier_fraction_before"] = stats(xy)
    for _ in range(p["iterations"]):
        q = _apply(xy, c, x[0], x[1:3], x[3])
        d, g = field.lookup(q)
        w = np.clip(1 - (d / field.max_dist) ** 2, 0, 1) ** 2        # Tukey-like: the truncated 'no map point near' residuals get no weight
        rel = q - c
        J = np.stack([g[:, 0] * (-rel[:, 1]) + g[:, 1] * rel[:, 0], g[:, 0], g[:, 1], g[:, 0] * rel[:, 0] + g[:, 1] * rel[:, 1]], 1)
        A = (J * w[:, None]).T @ J
        b = (J * w[:, None]).T @ d
        A_p = A + np.diag(w_prior ** 2)
        step = np.linalg.solve(A_p, -(b + w_prior ** 2 * x))
        x = x + step
        if np.max(np.abs(step) / np.array([0.001, 0.001, 0.001, 0.001])) < 1:
            break
    q = _apply(xy, c, x[0], x[1:3], x[3])
    d, g = field.lookup(q)
    w = np.clip(1 - (d / field.max_dist) ** 2, 0, 1) ** 2
    rel = q - c
    J = np.stack([g[:, 0] * (-rel[:, 1]) + g[:, 1] * rel[:, 0], g[:, 0], g[:, 1], g[:, 0] * rel[:, 0] + g[:, 1] * rel[:, 1]], 1)
    ev = np.linalg.eigvalsh((J * w[:, None]).T @ J)
    out["condition"] = float(ev[-1] / max(ev[0], 1e-12))
    out["theta_deg"], out["shift_m"], out["scale_change_rel"] = float(np.degrees(x[0])), x[1:3].copy(), float(np.exp(x[3]) - 1)
    out["rms_after_m"], out["inlier_fraction_after"] = stats(q)
    problems = []
    if out["inlier_fraction_after"] < p["min_inlier_fraction"]:
        problems.append(f"inlier share {out['inlier_fraction_after']:.2f} < {p['min_inlier_fraction']}")
    if not (out["rms_after_m"] <= p["max_rms_m"]):
        problems.append(f"rms {out['rms_after_m']:.3f} m > {p['max_rms_m']}")
    if abs(out["theta_deg"]) > p["max_theta_deg"]:
        problems.append(f"yaw change {out['theta_deg']:.1f} deg > {p['max_theta_deg']}")
    if np.linalg.norm(out["shift_m"]) > p["max_shift_m"]:
        problems.append(f"shift {np.linalg.norm(out['shift_m']):.2f} m > {p['max_shift_m']}")
    if abs(out["scale_change_rel"]) > p["max_scale_rel"]:
        problems.append(f"scale change {100 * out['scale_change_rel']:.1f} % > {100 * p['max_scale_rel']:.0f} %")
    if not problems and out["inlier_fraction_after"] < out["inlier_fraction_before"]:
        problems.append("fit did not improve the inlier share")
    if problems:
        out["reason"] = "; ".join(problems)
        return out
    out["accepted"] = True
    return out


def apply_registration(points, reg, slice_z):
    """Apply an accepted registration to 3D map-frame points (N,3): the planar similarity about the slice centroid; the height scales about the slice plane (z = slice_z), so the LiDAR plane stays fixed."""
    pts = np.asarray(points, float)
    if not reg["accepted"]:
        return pts.copy()
    th, s = np.radians(reg["theta_deg"]), 1.0 + reg["scale_change_rel"]
    c = reg["centre"]
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    xy = c + s * (pts[:, :2] - c) @ R.T + reg["shift_m"]
    return np.c_[xy, slice_z + s * (pts[:, 2] - slice_z)]
