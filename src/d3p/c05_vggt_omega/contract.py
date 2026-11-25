"""C5: the output contract of one VGGT-Omega window and the packing/validation around the model call (pure numpy, testable without a GPU)."""

import numpy as np

FIELDS = ("frame_indices", "c2w", "K", "depth", "conf", "image_hw", "fov_deg", "ms", "peak_mem_gb")


def w2c_to_c2w(extr):
    """(S, 3, 4) world-to-camera (OpenCV) -> (S, 4, 4) camera-to-world."""
    e = np.asarray(extr, np.float64)
    m = np.tile(np.eye(4), (len(e), 1, 1))
    m[:, :3, :4] = e
    return np.linalg.inv(m)


def fov_deg(K, hw):
    """Per-view (horizontal, vertical) field of view in degrees from the intrinsics and the image size (H, W)."""
    K = np.asarray(K, np.float64)
    h, w = hw
    return np.degrees(np.stack([2 * np.arctan(w / (2 * K[:, 0, 0])), 2 * np.arctan(h / (2 * K[:, 1, 1]))], axis=1))


def pack_window(frame_indices, extr, intr, depth, conf, ms, peak_mem_gb):
    """Model outputs of one window -> contract dict. depth/conf may carry a trailing singleton axis; both are stored as float16 (S, H, W)."""
    depth = np.asarray(depth, np.float32)
    conf = np.asarray(conf, np.float32)
    if depth.ndim == 4:
        depth = depth[..., 0]
    if conf.ndim == 4:
        conf = conf[..., 0]
    hw = np.array(depth.shape[1:], int)
    K = np.asarray(intr, np.float64)
    return {"frame_indices": np.asarray(frame_indices, int), "c2w": w2c_to_c2w(extr), "K": K, "depth": depth.astype(np.float16),
            "conf": conf.astype(np.float16), "image_hw": hw, "fov_deg": fov_deg(K, hw), "ms": float(ms), "peak_mem_gb": float(peak_mem_gb)}


def validate_window(w, window=32):
    """Contract check: returns a list of problems (empty = valid)."""
    p = []
    for k in FIELDS:
        if k not in w:
            p.append(f"missing field {k}")
    if p:
        return p
    S = len(w["frame_indices"])
    if S != window:
        p.append(f"{S} frames, expected {window}")
    H, W = w["image_hw"]
    for k, shape in (("c2w", (S, 4, 4)), ("K", (S, 3, 3)), ("depth", (S, H, W)), ("conf", (S, H, W)), ("fov_deg", (S, 2))):
        if np.asarray(w[k]).shape != shape:
            p.append(f"{k} has shape {np.asarray(w[k]).shape}, expected {shape}")
    if np.asarray(w["depth"]).dtype != np.float16 or np.asarray(w["conf"]).dtype != np.float16:
        p.append("depth/conf must be float16")
    if not np.all(np.isfinite(w["c2w"])):
        p.append("non-finite camera pose")
    elif not np.allclose(w["c2w"][:, 3], [0, 0, 0, 1], atol=1e-6) or not np.allclose(np.linalg.det(w["c2w"][:, :3, :3]), 1.0, atol=1e-3):
        p.append("c2w is not a rigid transform")
    if np.any(np.asarray(w["K"])[:, 0, 0] <= 0) or np.any(np.asarray(w["K"])[:, 1, 1] <= 0):
        p.append("non-positive focal length")
    return p


def compare_windows(a, b):
    """Reproducibility between two runs of the same window: maximum camera-centre difference (model units, relative to the window's centre spread),
    maximum rotation difference (deg) and the median / 99th percentile relative depth difference."""
    ca, cb = a["c2w"][:, :3, 3], b["c2w"][:, :3, 3]
    spread = np.max(np.linalg.norm(ca[:, None] - ca[None], axis=2)) or 1.0
    dR = np.einsum("sij,skj->sik", a["c2w"][:, :3, :3], b["c2w"][:, :3, :3])
    ang = np.degrees(np.arccos(np.clip((np.trace(dR, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    da, db = a["depth"].astype(np.float32), b["depth"].astype(np.float32)
    rel = np.abs(da - db) / np.maximum(np.abs(da), 1e-6)
    return {"centre_diff_rel_to_spread_max": float(np.max(np.linalg.norm(ca - cb, axis=1)) / spread), "rotation_diff_deg_max": float(ang.max()),
            "depth_rel_diff_median": float(np.median(rel)), "depth_rel_diff_p99": float(np.percentile(rel, 99))}
