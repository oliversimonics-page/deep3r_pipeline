"""Independent check of the wheel odometry's distance scale with the LiDAR: 2D ICP between the scans of consecutive keyframes (initialised with the odometry),
compared with the odometry step. Also the turning angle. If sum(odom step) / sum(ICP step) is not 1, the pose-based scale inherits that error.
usage: c03_diag_odom.py <windows_dir> <recordings_dir>"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from d3p.c01_contract.extract import extract_recording  # noqa: E402
from d3p.common.config import load_config  # noqa: E402
from d3p.common.reporting import write_report  # noqa: E402

cfg = load_config(ROOT / "configs" / "pipeline.yaml")
wdir, rdir = Path(sys.argv[1]), Path(sys.argv[2])
STRIDE = int(sys.argv[3]) if len(sys.argv) > 3 else 1


def scan_xy(s, rmin=0.25, rmax=6.0):
    r = np.asarray(s.ranges, float)
    a = s.angle_min + np.arange(len(r)) * s.angle_increment
    ok = np.isfinite(r) & (r > rmin) & (r < rmax)
    return np.c_[r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])]


def icp(src, dst, T0, iters=30, reject=0.25):
    """Rigid 2D ICP: find T (3x3) with T @ src ~ dst, starting at T0. Returns (T, rms of the inlier residuals, inlier fraction)."""
    T = T0.copy()
    for _ in range(iters):
        p = src @ T[:2, :2].T + T[:2, 2]
        d2 = ((p[:, None, :] - dst[None, :, :]) ** 2).sum(-1)
        j = d2.argmin(1)
        d = np.sqrt(d2[np.arange(len(p)), j])
        m = d < reject
        if m.sum() < 20:
            return T, np.inf, 0.0
        a, b = p[m], dst[j[m]]
        ca, cb = a.mean(0), b.mean(0)
        u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
        R = vt.T @ np.diag([1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
        dT = np.eye(3)
        dT[:2, :2] = R
        dT[:2, 2] = cb - R @ ca
        T = dT @ T
    p = src @ T[:2, :2].T + T[:2, 2]
    d = np.sqrt(((p[:, None, :] - dst[None, :, :]) ** 2).sum(-1).min(1))
    m = d < reject
    return T, float(np.sqrt(np.mean(d[m] ** 2))) if m.any() else np.inf, float(m.mean())


def planar(T4):
    T = np.eye(3)
    T[:2, :2], T[:2, 2] = T4[:2, :2], T4[:2, 3]
    return T


rows, per_window = [], []
for name in sorted(p.name for p in wdir.iterdir() if p.is_dir()):
    meta = json.load(open(wdir / name / "windows.json"))
    rec = extract_recording(str(rdir / name / "bag"), "/mecanumbot/camera/image/compressed", "/mecanumbot/scan", skip_start=1.0, skip_end=1.0, identity_map=True)
    for w in meta["windows"]:
        idx = w["frame_indices"]
        so = si = yo = yi = 0.0
        n = 0
        for a, b in zip(idx[:-STRIDE], idx[STRIDE:]):
            fa, fb = rec.frames[a], rec.frames[b]
            if fa.scan.t_header == fb.scan.t_header:
                continue                                                          # the same sweep: no information
            T_rel = np.linalg.inv(planar(fa.T_map_base)) @ planar(fb.T_map_base)          # pose of b in the frame of a (odometry)
            Ti, rms, inl = icp(scan_xy(fb.scan), scan_xy(fa.scan), T_rel)
            if not np.isfinite(rms) or rms > 0.08 or inl < 0.5:
                continue
            so += np.hypot(*T_rel[:2, 2])
            si += np.hypot(*Ti[:2, 2])
            yo += abs(np.arctan2(T_rel[1, 0], T_rel[0, 0]))
            yi += abs(np.arctan2(Ti[1, 0], Ti[0, 0]))
            n += 1
        per_window.append({"recording": name, "window": w["window"], "pairs_used": n, "odom_path_m": round(so, 3), "icp_path_m": round(si, 3),
                           "odom_over_icp_path": round(so / si, 3) if si > 0.05 else None, "odom_over_icp_turn": round(yo / yi, 3) if yi > 0.05 else None})
    print(name, "done", flush=True)

r = np.array([x["odom_over_icp_path"] for x in per_window if x["odom_over_icp_path"]])
t = np.array([x["odom_over_icp_turn"] for x in per_window if x["odom_over_icp_turn"]])
tot_o, tot_i = sum(x["odom_path_m"] for x in per_window), sum(x["icp_path_m"] for x in per_window)
res = {"windows": per_window, "summary": {"windows_used": int(len(r)), "odom_over_icp_path_median": round(float(np.median(r)), 3), "iqr": [round(float(v), 3) for v in np.percentile(r, [25, 75])],
                                          "total_odom_m": round(tot_o, 2), "total_icp_m": round(tot_i, 2), "total_ratio": round(tot_o / tot_i, 3),
                                          "odom_over_icp_turn_median": round(float(np.median(t)), 3)}}
print(json.dumps(res["summary"], indent=1))
print(write_report(f"c03_diag_odom_stride{STRIDE}", res, cfg, ROOT, ROOT / "reports")[0].name)
