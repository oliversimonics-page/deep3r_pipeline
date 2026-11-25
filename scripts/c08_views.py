"""C8 evidence on the three recordings: LiDAR-stripe pairs of all 1024 views (32 windows x 32 views), filter losses, usable pairs per view, the LDS-02 range limits seen in the
raw scans, a per-window preview of the stripe scale (median ratio) next to the pose scale of the golden v1 reference, and an overlay sheet of 20 random views.
usage: c08_views.py <c05_dir> <windows_dir> <recordings_dir> <sheet.jpg>"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from d3p.c01_contract.extract import extract_recording  # noqa: E402
from d3p.c02_geometry import corrected_T_base_optical  # noqa: E402
from d3p.c08_stripe import STAGES, depth_edge_mask, view_pairs, view_quality  # noqa: E402
from d3p.common.config import load_config  # noqa: E402
from d3p.common.reporting import write_report  # noqa: E402

cfg = load_config(ROOT / "configs" / "pipeline.yaml")
p, g = cfg["stripe"], cfg["geometry"]
c05, wdir, rdir, sheet = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
d = yaml.safe_load(open(ROOT / "datasets" / "robot_20261125_camera.yaml"))["pooled"]
dp, dr = d["camera_delta_pitch_deg"], d["camera_delta_roll_deg"]
gold = json.load(open(ROOT / "datasets" / "golden_v1_2026-11-25.json"))["recordings"]
LZ = g["lidar_height_m"] - 0.01
no_mask = None
res = {"config": p, "stages": list(STAGES), "windows": []}
stage_sum = np.zeros(len(STAGES))
usable_per_view, weak_flags, spreads, ratios_all = [], [], [], []
raw_ranges = []
views_for_sheet = []

for name in sorted(p_.name for p_ in wdir.iterdir() if p_.is_dir()):
    meta = json.load(open(wdir / name / "windows.json"))
    rec = extract_recording(str(rdir / name / "bag"), "/mecanumbot/camera/image/compressed", "/mecanumbot/scan", skip_start=1.0, skip_end=1.0, identity_map=True)
    for f in rec.frames[::5]:
        r = np.asarray(f.scan.ranges, float)
        raw_ranges.append(r[np.isfinite(r)])
    gw = {w["window"]: w.get("s_A") for w in gold[name]["windows"]}
    for w in meta["windows"]:
        z = np.load(c05 / name / f"window_{w['window']:03d}.npz")
        dep, conf, K = z["depth"].astype(np.float32), z["conf"].astype(np.float32), z["K"]
        ok = np.isfinite(dep) & (dep > 0)
        thr = float(np.quantile(conf[ok], p["conf_quantile"]))
        win_ratios, win_usable, win_weak = [], [], 0
        for k, fi in enumerate(w["frame_indices"]):
            fr = rec.frames[fi]
            T = corrected_T_base_optical(fr.T_base_optical, dp, dr)
            em = depth_edge_mask(dep[k], p["edge_rel_grad"], p["edge_dilate_px"])
            pr = view_pairs(fr.scan.ranges, fr.scan.angle_min, fr.scan.angle_increment, T, dep[k], conf[k], K[k], LZ, p, thr, em)
            q = view_quality(pr, p)
            stage_sum += np.array(pr["counts"])
            usable_per_view.append(q["usable"])
            weak_flags.append(q["weak"])
            if q["usable"] > 1:
                spreads.append(q["range_spread"])
            win_ratios += list(pr["ratio"])
            win_usable.append(q["usable"])
            win_weak += q["weak"]
            views_for_sheet.append((name, w["window"], k, fi, pr, fr, T, dep[k], conf[k], K[k], em))
        wr = np.array(win_ratios)
        ratios_all.append(wr)
        row = {"recording": name[-4:], "window": w["window"], "pairs": int(len(wr)), "views_weak": int(win_weak), "usable_per_view_median": float(np.median(win_usable)),
               "s_B_preview_median_ratio": round(float(np.median(wr)), 3) if len(wr) else None, "s_B_preview_mad_rel": round(float(1.4826 * np.median(np.abs(wr - np.median(wr))) / np.median(wr)), 3) if len(wr) else None,
               "s_A_slam_golden": gw.get(w["window"])}
        res["windows"].append(row)
    print(name, "done", flush=True)

U = np.array(usable_per_view)
rr = np.concatenate(raw_ranges)
res["stage_survivors_total"] = {s: int(v) for s, v in zip(STAGES, stage_sum)}
res["stage_survivors_share_of_valid_range_beams"] = {s: round(float(v / stage_sum[1]), 3) for s, v in zip(STAGES, stage_sum)}
res["views"] = {"total": int(len(U)), "usable_pairs_quantiles_min_10_25_50_75_90_max": [int(v) for v in np.percentile(U, [0, 10, 25, 50, 75, 90, 100])],
                "share_with_at_least_15": round(float((U >= 15).mean()), 3), "share_with_at_least_10": round(float((U >= 10).mean()), 3), "share_with_zero": round(float((U == 0).mean()), 3),
                "range_spread_quantiles_10_50_90": [round(float(v), 2) for v in np.percentile(spreads, [10, 50, 90])]}
res["lds02_ranges_in_the_data"] = {"scan_returns_checked": int(len(rr)), "zero_or_negative": int((rr <= 0).sum()), "min_positive_m": round(float(rr[rr > 0].min()), 3), "p0.5_positive_m": round(float(np.percentile(rr[rr > 0], 0.5)), 3),
                                   "below_0.16_m": int(((rr > 0) & (rr < 0.16)).sum()), "between_0.12_and_0.16_m": int(((rr >= 0.12) & (rr < 0.16)).sum()), "above_8_m": int((rr > 8).sum()),
                                   "above_12_m": int(((rr > 12) & (rr < 99)).sum()), "equal_or_above_99_m_(driver_no_return)": int((rr >= 99).sum()), "max_below_99_m": round(float(rr[rr < 99].max()), 2)}
sa = np.array([[w["s_B_preview_median_ratio"], w["s_A_slam_golden"]] for w in res["windows"] if w["s_B_preview_median_ratio"] and w["s_A_slam_golden"]])
res["preview_sB_vs_sA"] = {"windows": int(len(sa)), "s_B_over_s_A_median": round(float(np.median(sa[:, 0] / sa[:, 1])), 3), "iqr": [round(float(v), 3) for v in np.percentile(sa[:, 0] / sa[:, 1], [25, 75])],
                           "min_max": [round(float((sa[:, 0] / sa[:, 1]).min()), 3), round(float((sa[:, 0] / sa[:, 1]).max()), 3)]}
print(json.dumps({k: res[k] for k in ("stage_survivors_share_of_valid_range_beams", "views", "lds02_ranges_in_the_data", "preview_sB_vs_sA")}, indent=1), flush=True)

rng = np.random.default_rng(0)
tiles = []
for i in sorted(rng.choice(len(views_for_sheet), 20, replace=False)):
    name, wi, k, fi, pr, fr, T, dep, conf, K, em = views_for_sheet[i]
    img = cv2.imdecode(np.frombuffer(fr.jpg, np.uint8), cv2.IMREAD_COLOR)
    cand = view_pairs(fr.scan.ranges, fr.scan.angle_min, fr.scan.angle_increment, T, dep, np.full_like(conf, 1e9), K, LZ, p, -np.inf, np.zeros_like(em))
    sx, sy = img.shape[1] / dep.shape[1], img.shape[0] / dep.shape[0]
    for u, v in zip(cand["u"], cand["v"]):
        cv2.circle(img, (int(u * sx), int(v * sy)), 7, (160, 160, 160), -1)
    for u, v in zip(pr["u"], pr["v"]):
        cv2.circle(img, (int(u * sx), int(v * sy)), 8, (0, 230, 0), -1)
    cv2.putText(img, f"{name[-4:]} w{wi} #{fi}  {len(pr['beam'])}/{len(cand['beam'])}", (14, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 4)
    tiles.append(cv2.resize(img, (480, 270)))
sheet.parent.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(sheet), np.vstack([np.hstack(tiles[r:r + 4]) for r in range(0, 20, 4)]), [cv2.IMWRITE_JPEG_QUALITY, 88])
print("sheet", sheet)
print(write_report("c08_views", res, cfg, ROOT, ROOT / "reports")[0].name)
