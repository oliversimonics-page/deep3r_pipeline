"""C4: keyframe selection and window formation. Pure logic on poses; deterministic."""

import numpy as np


def select_keyframes(xy, yaw, min_dist=0.05, min_yaw_deg=3.0, uniform_step=None):
    """Indices of the keyframes. Motion rule: frame 0 is a keyframe; a later frame becomes one when it has moved >= min_dist or turned >= min_yaw_deg
    relative to the last keyframe (so a robot standing still produces none, and a spin in place produces one per min_yaw_deg).
    uniform_step=k ignores the motion and takes every k-th frame (the old rule, for comparison)."""
    n = len(xy)
    if n == 0:
        return np.array([], int)
    if uniform_step:
        return np.arange(0, n, int(uniform_step))
    xy, yaw = np.asarray(xy, float), np.asarray(yaw, float)
    keys, last = [0], 0
    thr = np.deg2rad(min_yaw_deg)
    for i in range(1, n):
        dyaw = abs((yaw[i] - yaw[last] + np.pi) % (2 * np.pi) - np.pi)
        if np.hypot(*(xy[i] - xy[last])) >= min_dist - 1e-9 or dyaw >= thr - 1e-9:
            keys.append(i)
            last = i
    return np.array(keys, int)


def window_starts(n, window=32, overlap=8):
    """Window start positions (in keyframe indices). Regular windows advance by window - overlap while they fit completely; if keyframes are left over
    after the last regular window, one more window aligned to the end is added (it overlaps its predecessor by more than `overlap`; marked as tail).
    Fewer than `window` keyframes: no window. Returns (starts, tail_flags)."""
    if n < window:
        return [], []
    step = window - overlap
    starts = list(range(0, n - window + 1, step))
    tails = [False] * len(starts)
    if starts[-1] + window < n:
        starts.append(n - window)
        tails.append(True)
    return starts, tails


def camera_centres(T_map_base, T_base_optical):
    return np.array([(tm @ tb)[:3, 3] for tm, tb in zip(T_map_base, T_base_optical)])


def spread(centres):
    """Camera-centre spread of a window: the diameter (largest pairwise distance)."""
    c = np.asarray(centres, float)
    return float(np.max(np.linalg.norm(c[:, None, :] - c[None, :, :], axis=2))) if len(c) else 0.0


def build_windows(frames, window=32, overlap=8, min_spread=0.10, min_dist=0.05, min_yaw_deg=3.0, uniform_step=None):
    """frames: list of d3p Frame records. Returns dict with the keyframe indices (into frames) and the window list; every window carries its frame
    indices, times, camera-centre spread and the pose-scale validity flag (spread >= min_spread)."""
    T_mb = [f.T_map_base for f in frames]
    xy = np.array([[t[0, 3], t[1, 3]] for t in T_mb])
    yaw = np.array([np.arctan2(t[1, 0], t[0, 0]) for t in T_mb])
    keys = select_keyframes(xy, yaw, min_dist, min_yaw_deg, uniform_step)
    cc = camera_centres([T_mb[k] for k in keys], [frames[k].T_base_optical for k in keys])
    starts, tails = window_starts(len(keys), window, overlap)
    wins = []
    for w, (s, tail) in enumerate(zip(starts, tails)):
        ks = keys[s:s + window]
        sp = spread(cc[s:s + window])
        wins.append({"window": w, "keyframe_start": int(s), "frame_indices": [int(k) for k in ks], "t0": float(frames[ks[0]].t),
                     "t1": float(frames[ks[-1]].t), "spread_m": round(sp, 4), "pose_scale_valid": bool(sp >= min_spread), "aligned_tail": bool(tail)})
    return {"n_frames": len(frames), "keyframes": [int(k) for k in keys], "windows": wins}
