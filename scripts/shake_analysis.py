"""Camera shake analysis. Per frame pair (33 ms) the global image shift (phase correlation on 320x180 grey images); the high-pass part (shift minus a 9-frame moving average) is the
shake, the slow part is the intended motion. Reported in pixels of the 1280x720 image and in degrees (1 px ~ 0.042 deg), for standing and moving robot separately, plus the sharpness
(variance of the Laplacian) against speed, and the relation of the per-window shake to the per-window errors (C7 entry check, C9). usage: shake_analysis.py <recordings_dir> <slam_dir> <windows_dir>"""
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from d3p.c01_contract.extract import extract_recording  # noqa: E402
from d3p.common.config import load_config  # noqa: E402
from d3p.common.reporting import write_report  # noqa: E402

cfg = load_config(ROOT / "configs" / "pipeline.yaml")
rdir, sdir, wdir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
PX_DEG = 0.042                                              # 1 px of the 1280-wide image in degrees (focal ~1370 px)
S = 4                                                       # downscale factor 1280 -> 320
win = cv2.createHanningWindow((320, 180), cv2.CV_32F)
res = {"deg_per_px": PX_DEG, "recordings": {}}
perwin = {}


def smooth(a, k=9):
    kern = np.ones(k) / k
    return np.convolve(np.pad(a, (k // 2, k // 2), mode="edge"), kern, mode="valid")


for name in sorted(p.name for p in rdir.iterdir() if p.is_dir()):
    rec = extract_recording(str(rdir / name / "bag"), "/mecanumbot/camera/image/compressed", "/mecanumbot/scan", tf_bag=str(sdir / ("slam_tf_" + name[-4:])), skip_start=1.0, skip_end=1.0)
    n = len(rec.frames)
    grey = [cv2.resize(cv2.imdecode(np.frombuffer(f.jpg, np.uint8), cv2.IMREAD_GRAYSCALE), (320, 180), interpolation=cv2.INTER_AREA).astype(np.float32) for f in rec.frames]
    lap = np.array([cv2.Laplacian(cv2.resize(cv2.imdecode(np.frombuffer(f.jpg, np.uint8), cv2.IMREAD_GRAYSCALE), (640, 360), interpolation=cv2.INTER_AREA), cv2.CV_32F).var() for f in rec.frames])
    dx, dy, resp = np.zeros(n), np.zeros(n), np.zeros(n)
    for i in range(1, n):
        (sx, sy), r = cv2.phaseCorrelate(grey[i - 1], grey[i], win)
        dx[i], dy[i], resp[i] = sx * S, sy * S, r
    t = np.array([f.t for f in rec.frames])
    xy = np.array([f.T_map_base[:2, 3] for f in rec.frames])
    yaw = np.unwrap([np.arctan2(f.T_map_base[1, 0], f.T_map_base[0, 0]) for f in rec.frames])
    k = 15
    speed = np.zeros(n)
    yrate = np.zeros(n)
    sp = np.hypot(*(xy[k:] - xy[:-k]).T) / (t[k:] - t[:-k])
    yr = np.abs(yaw[k:] - yaw[:-k]) / (t[k:] - t[:-k])
    speed[k // 2: k // 2 + len(sp)] = sp
    yrate[k // 2: k // 2 + len(yr)] = yr
    ok = resp > 0.05                                            # reliable correlation peaks only
    dy_hp, dx_hp = dy - smooth(dy), dx - smooth(dx)
    still = (speed < 0.03) & (yrate < 0.03) & ok
    slow = (speed >= 0.03) & (speed < 0.15) & (yrate < 0.15) & ok
    fast = (speed >= 0.15) & (yrate < 0.15) & ok
    turning = (yrate >= 0.15) & ok
    rms = lambda a, m: round(float(np.sqrt(np.mean(a[m] ** 2))), 2) if m.sum() > 20 else None  # noqa: E731
    rec_res = {"frames": n, "reliable_pairs": int(ok.sum()), "groups": {}}
    for gname, m in (("still", still), ("moving_slow_<0.15m/s", slow), ("moving_fast_>=0.15m/s", fast), ("turning_>=0.15rad/s", turning)):
        rec_res["groups"][gname] = {"frames": int(m.sum()), "vertical_shake_rms_px": rms(dy_hp, m), "horizontal_shake_rms_px": rms(dx_hp, m),
                                    "vertical_shake_rms_deg": None if rms(dy_hp, m) is None else round(rms(dy_hp, m) * PX_DEG, 3), "sharpness_laplacian_var_median": round(float(np.median(lap[m])), 1) if m.sum() > 20 else None}
    rec_res["vertical_shake_peak_p99_px"] = round(float(np.percentile(np.abs(dy_hp[ok & ~still]), 99)), 1)
    rec_res["sharpness_vs_speed_corr"] = round(float(np.corrcoef(lap[ok], speed[ok])[0, 1]), 2)
    res["recordings"][name] = rec_res
    meta = json.load(open(wdir / name / "windows.json"))
    for w in meta["windows"]:
        idx = np.array(w["frame_indices"])
        m = np.zeros(n, bool)
        for a, b in zip(idx[:-1], idx[1:]):
            m[a:b + 1] = True
        m &= ok & ~still
        perwin[(name[-4:], w["window"])] = {"shake_px": float(np.sqrt(np.mean(dy_hp[m] ** 2))) if m.sum() > 20 else np.nan, "blur": float(np.median(lap[idx]))}
    print(name, json.dumps(rec_res["groups"]), flush=True)

c7 = json.load(open(sorted(glob.glob(str(ROOT / "reports" / "*_c07_entry_check_*.json")))[-1]))["results"]["windows"]
c9 = json.load(open(sorted(glob.glob(str(ROOT / "reports" / "*_c09_stripe_scale_*.json")))[-1]))["results"]["windows"]
rot = {(x["recording"], x["window"]): x for x in json.load(open(sorted(glob.glob(str(ROOT / "reports" / "*_c07_entry_check_*.json")))[-1]))["results"]["part3_rotation"]["windows"]}
rows = []
for a in c7:
    key = (a["recording"], a["window"])
    b = next((x for x in c9 if (x["recording"], x["window"]) == key), None)
    if key in perwin and a.get("median_ratio") and b and b["s_B_over_s_A"] and key in rot:
        rows.append((perwin[key]["shake_px"], perwin[key]["blur"], abs(a["median_ratio"] - 1), abs(b["s_B_over_s_A"] - 1), b["mad_rel"], rot[key]["rot_resid_median"], rot[key]["tilt_part_median"]))
Rr = np.array(rows)
Rr = Rr[np.isfinite(Rr[:, 0])]


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return round(float(np.corrcoef(ra, rb)[0, 1]), 2)


res["per_window_relation"] = {"windows": int(len(Rr)), "shake_px_quantiles_min_50_max": [round(float(v), 2) for v in np.percentile(Rr[:, 0], [0, 50, 100])],
                              "spearman_shake_vs": {"slab_scale_error_|median_ratio-1|": spearman(Rr[:, 0], Rr[:, 2]), "|s_B/s_A-1|": spearman(Rr[:, 0], Rr[:, 3]), "stripe_pair_scatter_mad_rel": spearman(Rr[:, 0], Rr[:, 4]),
                                                    "rotation_residual_median_deg": spearman(Rr[:, 0], Rr[:, 5]), "tilt_part_of_rotation_residual": spearman(Rr[:, 0], Rr[:, 6])},
                              "spearman_blur(laplacian_var)_vs": {"slab_scale_error": spearman(Rr[:, 1], Rr[:, 2]), "stripe_pair_scatter": spearman(Rr[:, 1], Rr[:, 4])}}
print(json.dumps(res["per_window_relation"], indent=1))
print(write_report("shake_analysis", res, cfg, ROOT, ROOT / "reports")[0].name)
