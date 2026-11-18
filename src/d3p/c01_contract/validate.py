"""C1 validator: returns a list of human-readable problems; an empty list means the recording satisfies the contract."""

import numpy as np


def _rigid_problem(m, name):
    m = np.asarray(m, float)
    if m.shape != (4, 4):
        return f"{name}: shape {m.shape}, expected (4, 4)"
    if not np.isfinite(m).all():
        return f"{name}: contains NaN/inf"
    R = m[:3, :3]
    if not np.allclose(R @ R.T, np.eye(3), atol=1e-6) or abs(np.linalg.det(R) - 1.0) > 1e-6:
        return f"{name}: rotation is not orthonormal / not right-handed"
    if not np.allclose(m[3], [0, 0, 0, 1]):
        return f"{name}: bottom row is not [0 0 0 1]"
    return None


def validate_recording(rec, max_scan_dt=0.10, require_sector=False, min_image_fps=None):
    """min_image_fps: the minimum accepted image rate (configs/pipeline.yaml contract.min_image_fps, 7.0 since 2026-11-18); None disables the check."""
    problems = []
    if not rec.frames:
        return ["recording has no frames"]
    prev_t = -np.inf
    for k, f in enumerate(rec.frames):
        tag = f"frame {k}"
        if f.index != k:
            problems.append(f"{tag}: index {f.index} != position {k}")
        if not np.isfinite(f.t):
            problems.append(f"{tag}: time is not finite")
        elif f.t <= prev_t:
            problems.append(f"{tag}: time {f.t} not strictly increasing (previous {prev_t})")
        else:
            prev_t = f.t
        if not isinstance(f.jpg, (bytes, bytearray)) or len(f.jpg) < 4:
            problems.append(f"{tag}: empty or non-bytes image")
        elif f.jpg[:2] != b"\xff\xd8" or f.jpg[-2:] != b"\xff\xd9":
            problems.append(f"{tag}: image is not a complete JPEG (missing SOI/EOI marker)")
        for nm in ("T_map_base", "T_base_optical"):
            p = _rigid_problem(getattr(f, nm), f"{tag} {nm}")
            if p:
                problems.append(p)
        s = f.scan
        r = np.asarray(s.ranges)
        if r.ndim != 1 or r.size < 3:
            problems.append(f"{tag}: scan has {r.size} beams")
        if not (s.angle_increment > 0):
            problems.append(f"{tag}: scan angle_increment {s.angle_increment} must be > 0")
        if not (s.range_max > s.range_min >= 0):
            problems.append(f"{tag}: scan range limits {s.range_min}..{s.range_max} invalid")
        if np.isinf(r).any():
            problems.append(f"{tag}: scan contains inf (must be NaN for invalid returns)")
        if abs(f.scan_dt_header) > max_scan_dt:
            problems.append(f"{tag}: |scan_dt_header| = {abs(f.scan_dt_header):.3f} s exceeds {max_scan_dt} s")
        if require_sector and not np.isfinite(f.scan_dt_sector):
            problems.append(f"{tag}: sector time not available")
    if min_image_fps and len(rec.frames) > 1:
        fps = 1.0 / float(np.median(np.diff([f.t for f in rec.frames])))
        if fps < min_image_fps:
            problems.append(f"image rate {fps:.2f} fps is below the required {min_image_fps} fps")
    cam = rec.camera
    if cam is not None:
        K = np.asarray(cam.K, float)
        if K.shape != (3, 3) or not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0:
            problems.append("camera: invalid K")
        if cam.width <= 0 or cam.height <= 0:
            problems.append("camera: invalid image size")
    return problems
