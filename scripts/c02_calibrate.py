"""Camera intrinsics + distortion from checkerboard shots (calib.io 8x11 squares = 7x10 inner corners, 15 mm squares).
Each folder is one independent series; the series are calibrated separately (repeatability) and together. Only shots where ALL corners are found are used.
usage: c02_calibrate.py <folder> [<folder> ...]"""
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from d3p.common.config import load_config  # noqa: E402
from d3p.common.reporting import write_report  # noqa: E402

cfg = load_config(ROOT / "configs" / "pipeline.yaml")
PATTERN, SQUARE = (10, 7), 0.015                       # inner corners (cols, rows) of the 8x11-square board; the board is portrait in the images
objp = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * SQUARE
W, H = 1280, 720


def find(path):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if g is None or g.shape[::-1] != (W, H):
        return None
    for pat in (PATTERN, PATTERN[::-1]):
        ok, c = cv2.findChessboardCornersSB(g, pat, flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
        if ok:
            return pat, c.reshape(-1, 2)
    return None


FLAGS = cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3 if "--simple" in sys.argv else 0


def calibrate(items, flags=None):
    flags = FLAGS if flags is None else flags
    obj = [o for o, _ in items]
    img = [c for _, c in items]
    rms, K, d, rv, tv = cv2.calibrateCamera(obj, img, (W, H), None, None, flags=flags)
    per = []
    for o, c, r, t in zip(obj, img, rv, tv):
        p, _ = cv2.projectPoints(o, r, t, K, d)
        per.append(float(np.sqrt(np.mean(np.sum((p.reshape(-1, 2) - c) ** 2, axis=1)))))
    return rms, K, d.ravel(), per


def fov(K):
    return (float(np.degrees(2 * np.arctan(W / (2 * K[0, 0])))), float(np.degrees(2 * np.arctan(H / (2 * K[1, 1])))))


def summary(tag, items):
    rms, K, d, per = calibrate(items)
    hf, vf = fov(K)
    return {"n_shots": len(items), "rms_reprojection_px": round(rms, 3), "worst_shot_px": round(max(per), 3),
            "fx": round(float(K[0, 0]), 2), "fy": round(float(K[1, 1]), 2), "cx": round(float(K[0, 2]), 2), "cy": round(float(K[1, 2]), 2),
            "dist_k1_k2_p1_p2_k3": [round(float(x), 5) for x in d], "hfov_deg": round(hf, 2), "vfov_deg": round(vf, 2)}


res, series = {}, {}
for folder in [a for a in sys.argv[1:] if not a.startswith("--")]:
    items, used, dropped = [], [], []
    for p in sorted(glob.glob(str(Path(folder) / "shot_*.jpg"))):
        r = find(p)
        if r is None:
            dropped.append(Path(p).name)
            continue
        pat, c = r
        o = np.zeros((pat[0] * pat[1], 3), np.float32)
        o[:, :2] = np.mgrid[0:pat[0], 0:pat[1]].T.reshape(-1, 2) * SQUARE
        items.append((o, c.astype(np.float32)))
        used.append(Path(p).name)
    series[folder] = items
    res[Path(folder).name] = {"found": len(used), "not_found_all_corners": dropped, **(summary(folder, items) if len(items) >= 8 else {"note": "fewer than 8 usable shots"})}
    print(Path(folder).name, res[Path(folder).name], flush=True)

allitems = [x for v in series.values() for x in v]
res["all_series_pooled"] = summary("all", allitems)
print("pooled", res["all_series_pooled"])
if len(series) >= 2:
    ks = [r for k, r in res.items() if isinstance(r, dict) and "fx" in r and k != "all_series_pooled"]
    res["between_series_range"] = {k: round(max(x[k] for x in ks) - min(x[k] for x in ks), 2) for k in ("fx", "fy", "cx", "cy", "hfov_deg", "vfov_deg")}
rng = np.random.default_rng(0)
boot = []
for _ in range(100):
    idx = rng.integers(0, len(allitems), len(allitems))
    try:
        _, K, d, _ = calibrate([allitems[i] for i in idx])
        boot.append([K[0, 0], K[1, 1], K[0, 2], K[1, 2], *fov(K)])
    except cv2.error:
        pass
b = np.array(boot)
res["bootstrap_sd_pooled"] = dict(zip(("fx", "fy", "cx", "cy", "hfov_deg", "vfov_deg"), [round(float(x), 2) for x in b.std(axis=0)]))
res["assumed_before"] = {"hfov_deg": cfg["geometry"]["hfov_deg"], "vfov_deg": cfg["geometry"]["vfov_deg"]}
res["method"] = "cv2.calibrateCamera, findChessboardCornersSB, 7x10 inner corners, 15 mm squares; pinhole + 5 distortion coefficients (or k1,k2 only with --simple)"
print(json.dumps(res["bootstrap_sd_pooled"]), res.get("between_series_range"))
print(write_report("c02_calibration_simple" if "--simple" in sys.argv else "c02_calibration", res, cfg, ROOT, ROOT / "reports")[0].name)
