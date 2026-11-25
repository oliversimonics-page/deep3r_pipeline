"""C6: pose-based Sim(3) of one window (scale A). Maps the model's window frame to the robot/map frame:  p_robot = s * R @ p_model + t."""

import numpy as np


def mean_rotation(rotations):
    """Chordal mean of rotation matrices: the SO(3) projection of the arithmetic mean (circular mean for yaw-only rotations)."""
    M = np.sum(np.asarray(rotations, float), axis=0)
    u, _, vt = np.linalg.svd(M)
    d = np.sign(np.linalg.det(u @ vt))
    return u @ np.diag([1.0, 1.0, d]) @ vt


def rotation_angle_deg(R):
    # atan2 of the antisymmetric part and the trace: accurate near 0 deg, where arccos loses ~1e-6 deg
    sin = 0.5 * np.linalg.norm([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return float(np.degrees(np.arctan2(sin, (np.trace(R) - 1) / 2)))


def spread(centres):
    c = np.asarray(centres, float)
    return float(np.max(np.linalg.norm(c[:, None] - c[None], axis=2))) if len(c) else 0.0


def path_length(centres):
    c = np.asarray(centres, float)
    return float(np.sum(np.linalg.norm(np.diff(c, axis=0), axis=1)))


def fit_sim3(model_c2w, robot_c2w, min_spread=0.10, planar=False, max_sigma_rel=None):
    """model_c2w, robot_c2w: (S, 4, 4) camera-to-world poses of the same S frames in the model frame and in the robot/map frame.
    Rotation: chordal mean of R_robot_i @ R_model_i^T. Scale and translation: least squares on the camera centres with the rotation fixed.
    planar=True fits scale and translation on the horizontal (x, y) components only (the robot moves in a plane).
    Validity gate: the robot's camera-centre spread (diameter) must be >= min_spread; an invalid window gets NO scale (s_A = None).
    Second gate (max_sigma_rel, off by default): the standard error of the scale, sigma_rel = pos_rms / sqrt(sum |centred robot centres|^2), i.e. the position noise
    of the fit relative to the extent of the path; a window above the limit is invalid (its scale is kept in s_A_unvalidated for diagnostics only).
    Returns dict: valid, reason, s_A, R, t, T (4x4 Sim(3)), spread_m, rot_residual_deg (per frame), pos_rms_m, path_ratio (robot path / model path), sigma_rel."""
    Mc, Rc = np.asarray(model_c2w, float), np.asarray(robot_c2w, float)
    pm, pr = Mc[:, :3, 3], Rc[:, :3, 3]
    sp = spread(pr)
    out = {"valid": False, "reason": None, "s_A": None, "R": None, "t": None, "T": None, "spread_m": sp, "rot_residual_deg": None, "pos_rms_m": None, "path_ratio": None, "sigma_rel": None}
    if sp < min_spread:
        out["reason"] = f"camera-centre spread {sp:.3f} m < {min_spread} m"
        return out
    R = mean_rotation(np.einsum("sij,skj->sik", Rc[:, :3, :3], Mc[:, :3, :3]))
    a = (pm - pm.mean(axis=0)) @ R.T                          # model centres rotated into the robot frame, centred
    b = pr - pr.mean(axis=0)
    sl = slice(0, 2) if planar else slice(0, 3)
    den = float(np.sum(a[:, sl] ** 2))
    if den <= 0:
        out["reason"] = "degenerate model trajectory"
        return out
    s = float(np.sum(a[:, sl] * b[:, sl]) / den)
    t = pr.mean(axis=0) - s * R @ pm.mean(axis=0)
    if planar:
        t[2] = float(np.mean(pr[:, 2] - s * (pm @ R.T)[:, 2]))
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = s * R, t
    res_pos = pr - (s * pm @ R.T + t)
    rres = [rotation_angle_deg(R @ Mc[i, :3, :3] @ Rc[i, :3, :3].T) for i in range(len(Mc))]
    pl = path_length(pm)
    pos_rms = float(np.sqrt(np.mean(np.sum(res_pos ** 2, axis=1))))
    sigma_rel = float(pos_rms / np.sqrt(np.sum(b ** 2)))
    if max_sigma_rel is not None and sigma_rel > max_sigma_rel:
        out.update({"reason": f"scale standard error {sigma_rel:.3f} > {max_sigma_rel}", "sigma_rel": sigma_rel, "s_A_unvalidated": s, "pos_rms_m": pos_rms})
        return out
    out.update({"valid": True, "sigma_rel": sigma_rel, "s_A": s, "R": R, "t": t, "T": T, "rot_residual_deg": np.array(rres), "pos_rms_m": float(np.sqrt(np.mean(np.sum(res_pos ** 2, axis=1)))),
                "path_ratio": float(path_length(pr) / pl) if pl > 0 else None})
    return out
