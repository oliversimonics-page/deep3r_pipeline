"""C13: pose graph over the windows. Unknown per window: a Sim(3) p_map = s R (X - c_m) + c (7 numbers, parametrised as deltas around the initial placement: log-scale, a rotation vector, a
shift of the placed centre c). Factors (all robust, weights in the config):
  * robot pose, per keyframe of a window: the placed model camera centre and rotation against the robot's camera pose (SLAM x extrinsic), soft;
  * overlap, per pair of windows that share keyframes: the two placements of the same pixel (model-frame points of both windows, same frame and pixel) must coincide, residual relative to the range
    measured with the current scales (otherwise collapsing all scales to zero would make every overlap residual vanish);
  * scale prior (optional, per window): log s against the scale chosen by the selector, with its uncertainty;
  * slice (optional, per window, needs a distance field of the 2D map): the placed xy of the window's slice points (model-frame points that lie in the LiDAR slab under the initial placement)
    must lie on the map walls: residual = truncated distance to the nearest map point (C12's distance field) / sigma_slice_m. This is the LiDAR anchor the other factors lack.
No smoothness factor between window scales: every window has its own model normalisation, the scales legitimately differ by a factor of 2 between neighbours. The robot-pose factors anchor the
frame, so no gauge fixing is needed."""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation


@dataclass
class GraphWindow:
    id: int
    model_c2w: np.ndarray            # (S,4,4) camera-to-world in the model frame
    robot_c2w: np.ndarray            # (S,4,4) camera-to-world in the map frame (robot pose x extrinsic)
    init: tuple                      # (s0, R0, t0): p_map = s0 R0 p_model + t0
    scale_prior: tuple = None        # (s, sigma_rel) or None
    slice_xyz: np.ndarray = None     # (M,3) model-frame points of the LiDAR slice (optional)
    cm: np.ndarray = field(init=False)
    c0: np.ndarray = field(init=False)

    def __post_init__(self):
        s0, R0, t0 = self.init
        self.cm = np.asarray(self.model_c2w)[:, :3, 3].mean(axis=0)
        self.c0 = s0 * R0 @ self.cm + t0


def _sim3(w, x):
    s = w.init[0] * np.exp(x[0])
    R = Rotation.from_rotvec(x[1:4]).as_matrix() @ w.init[1]
    c = w.c0 + x[4:7]
    return s, R, c - s * R @ w.cm


def _residuals(x, wins, overlaps, p, field=None):
    sims = [_sim3(w, x[7 * i:7 * i + 7]) for i, w in enumerate(wins)]
    out, kinds = [], []
    for w, (s, R, t) in zip(wins, sims):
        Mc, Rc = np.asarray(w.model_c2w), np.asarray(w.robot_c2w)
        out.append(((s * Mc[:, :3, 3] @ R.T + t - Rc[:, :3, 3]) / p["sigma_pos_m"]).ravel())
        dR = Rotation.from_matrix(np.einsum("ij,sjk,slk->sil", R, Mc[:, :3, :3], Rc[:, :3, :3]))
        out.append((dR.as_rotvec() / np.radians(p["sigma_rot_deg"])).ravel())
        if w.scale_prior is not None:
            out.append(np.array([np.log(s / w.scale_prior[0]) / max(w.scale_prior[1], 1e-6)]))
        if field is not None and w.slice_xyz is not None:
            out.append(field.lookup((s * np.asarray(w.slice_xyz) @ R.T + t)[:, :2])[0] / p["sigma_slice_m"])
    for o in overlaps:
        ia, ib = o["ia"], o["ib"]
        sa, Ra, ta = sims[ia]
        sb, Rb, tb = sims[ib]
        d = (sa * o["X_a"] @ Ra.T + ta) - (sb * o["X_b"] @ Rb.T + tb)
        rng = 0.5 * (sa * o["r_a"] + sb * o["r_b"])                       # range under the CURRENT scales: shrinking the scales does not shrink the residual
        out.append((d / (p["sigma_pt_rel"] * np.maximum(rng, 0.5))[:, None]).ravel())
    return np.concatenate(out)


def _sparsity(wins, overlaps, n_res, field=None):
    """Jacobian sparsity: which window variables each residual block depends on."""
    S = lil_matrix((n_res, 7 * len(wins)), dtype=int)
    row = 0
    for i, w in enumerate(wins):
        n = len(w.model_c2w) * 3 * 2 + (1 if w.scale_prior is not None else 0) + (len(w.slice_xyz) if field is not None and w.slice_xyz is not None else 0)
        S[row:row + n, 7 * i:7 * i + 7] = 1
        row += n
    for o in overlaps:
        n = len(o["X_a"]) * 3
        S[row:row + n, 7 * o["ia"]:7 * o["ia"] + 7] = 1
        S[row:row + n, 7 * o["ib"]:7 * o["ib"] + 7] = 1
        row += n
    return S


def optimize(windows, overlaps, p, field=None):
    """windows: list of GraphWindow; overlaps: list of dicts a, b (window ids), X_a, X_b (N,3 model-frame points of the SAME pixels in window a and b), r_a, r_b (N,) their distances from the camera in MODEL units;
    p: the 'posegraph' config section; field: DistanceField of the 2D map (C12) or None (then the slice factor is off). Returns dict: sim3 {id: (s, R, t)}, cost_before, cost_after, per_window (scale change in %, rotation in deg, centre shift in cm), nfev, status."""
    idx = {w.id: i for i, w in enumerate(windows)}
    ov = [{**o, "ia": idx[o["a"]], "ib": idx[o["b"]]} for o in overlaps]
    x0 = np.zeros(7 * len(windows))
    r0 = _residuals(x0, windows, ov, p, field)
    sol = least_squares(_residuals, x0, args=(windows, ov, p, field), jac_sparsity=_sparsity(windows, ov, len(r0), field), loss=p["loss"], f_scale=p["loss_scale"], max_nfev=p["max_nfev"], x_scale="jac")
    sims = {w.id: _sim3(w, sol.x[7 * i:7 * i + 7]) for i, w in enumerate(windows)}
    rows = []
    for i, w in enumerate(windows):
        x = sol.x[7 * i:7 * i + 7]
        rows.append({"window": w.id, "scale_change_pct": float(100 * (np.exp(x[0]) - 1)), "rotation_deg": float(np.degrees(np.linalg.norm(x[1:4]))), "centre_shift_cm": float(100 * np.linalg.norm(x[4:7]))})
    return {"sim3": sims, "cost_before": float(0.5 * np.sum(r0 ** 2)), "cost_after": float(sol.cost) if p["loss"] == "linear" else float(0.5 * np.sum(_residuals(sol.x, windows, ov, p, field) ** 2)),
            "per_window": rows, "nfev": int(sol.nfev), "status": int(sol.status)}


def overlap_points(depth_a, conf_a, K_a, c2w_a, thr_a, depth_b, conf_b, K_b, c2w_b, thr_b, s0_a, s0_b, step=16, range_min=0.25, range_max=3.0):
    """Model-frame points of the pixels of one shared keyframe that both windows can see: every `step`-th pixel with a valid depth and a confidence above the window threshold in BOTH windows,
    whose range (initial placement) lies in [range_min, range_max]. depth/conf (H,W), K (3,3), c2w (4,4) of that keyframe in each window's model frame.
    Returns X_a, X_b (N,3 model-frame points) and r_a, r_b (N, camera distances in model units)."""
    H, W = depth_a.shape
    v, u = np.mgrid[0:H:step, 0:W:step]
    u, v = u.reshape(-1), v.reshape(-1)
    da, db = depth_a[v, u].astype(float), depth_b[v, u].astype(float)
    ok = np.isfinite(da) & np.isfinite(db) & (da > 0) & (db > 0) & (conf_a[v, u] >= thr_a) & (conf_b[v, u] >= thr_b)
    pix = np.stack([u[ok], v[ok], np.ones(ok.sum())], 1).astype(float)
    Xa = (pix @ np.linalg.inv(K_a).T) * da[ok, None]
    Xb = (pix @ np.linalg.inv(K_b).T) * db[ok, None]
    ra, rb = s0_a * np.linalg.norm(Xa, axis=1), s0_b * np.linalg.norm(Xb, axis=1)
    rng = 0.5 * (ra + rb)
    k = (rng >= range_min) & (rng <= range_max)
    Pa = (c2w_a @ np.c_[Xa[k], np.ones(k.sum())].T).T[:, :3]
    Pb = (c2w_b @ np.c_[Xb[k], np.ones(k.sum())].T).T[:, :3]
    return Pa, Pb, np.linalg.norm(Xa[k], axis=1), np.linalg.norm(Xb[k], axis=1)
