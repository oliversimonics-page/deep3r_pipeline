"""C9 evidence: the stripe scale s_B of every window of the three recordings against the pose scale s_A (golden v1 reference, slam_toolbox poses), with the leave-one-out error,
the validity gates, the Theil-Sen offset diagnostic, and the sensitivity to the confidence quantile.
usage: c09_report.py <c05_dir> <windows_dir> <recordings_dir>"""
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from d3p.c01_contract.extract import extract_recording  # noqa: E402
from d3p.c02_geometry import corrected_T_base_optical  # noqa: E402
from d3p.c08_stripe import depth_edge_mask, view_pairs  # noqa: E402
from d3p.c09_stripe_scale import leave_one_out, stripe_scale  # noqa: E402
from d3p.common.config import load_config  # noqa: E402
from d3p.common.reporting import write_report  # noqa: E402

cfg = load_config(ROOT / "configs" / "pipeline.yaml")
p, g = cfg["stripe"], cfg["geometry"]
c05, wdir, rdir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
d = yaml.safe_load(open(ROOT / "datasets" / "robot_20261125_camera.yaml"))["pooled"]
dp, dr = d["camera_delta_pitch_deg"], d["camera_delta_roll_deg"]
gold = json.load(open(ROOT / "datasets" / "golden_v1_2026-11-25.json"))["recordings"]
LZ = g["lidar_height_m"] - 0.01
QUANTILES = (0.0, 0.10, 0.30)
rows, sens = [], {q: [] for q in QUANTILES}

for name in sorted(p_.name for p_ in wdir.iterdir() if p_.is_dir()):
    meta = json.load(open(wdir / name / "windows.json"))
    rec = extract_recording(str(rdir / name / "bag"), "/mecanumbot/camera/image/compressed", "/mecanumbot/scan", skip_start=1.0, skip_end=1.0, identity_map=True)
    gw = {w["window"]: w for w in gold[name]["windows"]}
    for w in meta["windows"]:
        z = np.load(c05 / name / f"window_{w['window']:03d}.npz")
        dep, conf, K = z["depth"].astype(np.float32), z["conf"].astype(np.float32), z["K"]
        ok = np.isfinite(dep) & (dep > 0)
        edge = [depth_edge_mask(dep[k], p["edge_rel_grad"], p["edge_dilate_px"]) for k in range(len(dep))]
        T = [corrected_T_base_optical(rec.frames[fi].T_base_optical, dp, dr) for fi in w["frame_indices"]]
        by_q = {}
        for qn in QUANTILES:
            thr = float(np.quantile(conf[ok], qn)) if qn > 0 else -np.inf
            views = []
            for k, fi in enumerate(w["frame_indices"]):
                fr = rec.frames[fi]
                pr = view_pairs(fr.scan.ranges, fr.scan.angle_min, fr.scan.angle_increment, T[k], dep[k], conf[k], K[k], LZ, p, thr, edge[k])
                views.append(pr)
            by_q[qn] = views
            est = stripe_scale(views, p)
            sens[qn].append((name[-4:], w["window"], est["s_B_unvalidated"], est["valid"], gw[w["window"]].get("s_A"), est["n_pairs"]))
        views = by_q[p["conf_quantile"]]
        est = stripe_scale(views, p)
        loo = leave_one_out(views, p)
        sa = gw[w["window"]].get("s_A")
        rows.append({"recording": name[-4:], "window": w["window"], "pairs": est["n_pairs"], "views_with_pairs": est["n_views"], "valid": est["valid"], "reason": est["reason"],
                     "s_B": None if est["s_B"] is None else round(est["s_B"], 3), "s_B_unvalidated": None if est["s_B_unvalidated"] is None else round(est["s_B_unvalidated"], 3),
                     "se_rel": None if est["se_rel"] is None else round(est["se_rel"], 4), "mad_rel": None if est["mad_rel"] is None else round(est["mad_rel"], 3),
                     "inlier_fraction": None if est["inlier_fraction"] is None else round(est["inlier_fraction"], 3), "narrow": est["narrow"], "range_spread": None if est["range_spread"] is None else round(est["range_spread"], 2),
                     "theil_sen_offset_m": None if est["theil_sen_offset_m"] is None or not np.isfinite(est["theil_sen_offset_m"]) else round(est["theil_sen_offset_m"], 3),
                     "loo_median_abs_error": None if not np.isfinite(loo["median_abs_error"]) else round(loo["median_abs_error"], 4),
                     "s_A_slam": sa, "s_A_valid": w.get("valid", gw[w["window"]]["valid"]),
                     "s_B_over_s_A": None if (est["s_B_unvalidated"] is None or not sa) else round(est["s_B_unvalidated"] / sa, 3)})
        print(name[-4:], w["window"], {k: rows[-1][k] for k in ("pairs", "valid", "s_B", "s_B_over_s_A", "se_rel", "loo_median_abs_error")}, flush=True)

R = [r for r in rows if r["valid"] and r["s_A_slam"]]
ratio = np.array([r["s_B_over_s_A"] for r in R])
loo = np.array([r["loo_median_abs_error"] for r in rows if r["valid"] and r["loo_median_abs_error"] is not None])
res = {"config": p, "windows": rows,
       "validity": {"windows": len(rows), "valid": int(sum(r["valid"] for r in rows)), "invalid": [(r["recording"], r["window"], r["reason"]) for r in rows if not r["valid"]],
                    "narrow_flagged": int(sum(bool(r["narrow"]) for r in rows if r["valid"])), "s_A_invalid_windows": [(r["recording"], r["window"], r["valid"], r["s_B_unvalidated"]) for r in rows if not r["s_A_valid"]]},
       "s_B_vs_s_A": {"windows_both_valid": int(len(R)), "ratio_median": round(float(np.median(ratio)), 3), "ratio_quantiles_min_10_25_50_75_90_max": [round(float(v), 3) for v in np.percentile(ratio, [0, 10, 25, 50, 75, 90, 100])],
                      "windows_within_5_pct": int((np.abs(ratio - 1) <= 0.05).sum()), "windows_within_10_pct": int((np.abs(ratio - 1) <= 0.10).sum()), "windows_beyond_20_pct": int((np.abs(ratio - 1) > 0.20).sum())},
       "leave_one_out": {"windows": int(len(loo)), "median_abs_error_quantiles_50_90_max": [round(float(v), 4) for v in np.percentile(loo, [50, 90, 100])]},
       "se_rel_quantiles_50_90_max": [round(float(v), 4) for v in np.percentile([r["se_rel"] for r in rows if r["valid"]], [50, 90, 100])],
       "theil_sen_offset_m_quantiles_10_50_90": [round(float(v), 3) for v in np.nanpercentile([r["theil_sen_offset_m"] for r in rows if r["theil_sen_offset_m"] is not None], [10, 50, 90])],
       "conf_quantile_sensitivity": {}}
for qn, lst in sens.items():
    arr = np.array([[x[2] / x[4], x[5]] for x in lst if x[2] and x[4]])
    res["conf_quantile_sensitivity"][str(qn)] = {"windows": int(len(arr)), "s_B_over_s_A_median": round(float(np.median(arr[:, 0])), 3), "iqr": [round(float(v), 3) for v in np.percentile(arr[:, 0], [25, 75])],
                                                 "pairs_per_window_median": int(np.median(arr[:, 1])), "within_5_pct": int((np.abs(arr[:, 0] - 1) <= 0.05).sum()), "valid_windows": int(sum(x[3] for x in lst))}
print(json.dumps({k: res[k] for k in ("validity", "s_B_vs_s_A", "leave_one_out", "se_rel_quantiles_50_90_max", "theil_sen_offset_m_quantiles_10_50_90", "conf_quantile_sensitivity")}, indent=1), flush=True)
print(write_report("c09_stripe_scale", res, cfg, ROOT, ROOT / "reports")[0].name)
