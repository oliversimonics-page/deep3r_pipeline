"""C3 evidence: baselines 1-3 evaluated with the common yardstick on the windows of the three recordings.
usage: c03_report.py <c05_dir> <windows_dir> <recordings_dir> [frame_step]
Per window the model cloud is placed into the map by each baseline; for every `frame_step`-th frame of the window the cloud is compared with that frame's LiDAR
scan (slab agreement) and the floor height is measured in the robot base frame. The baselines use no LiDAR data (poses come from odometry), so no
leave-one-out split is needed here; it will be needed for the stripe scale (C9)."""
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from d3p.c01_contract.extract import extract_recording  # noqa: E402
from d3p.c02_geometry import corrected_T_base_optical  # noqa: E402
from d3p.c03_evaluation import bootstrap_ci, floor_stats, slab_agreement  # noqa: E402
from d3p.c03_evaluation.baselines import floor_scale, sim3_variants, unproject_window  # noqa: E402
from d3p.common.config import load_config  # noqa: E402
from d3p.common.reporting import write_report  # noqa: E402

cfg = load_config(ROOT / "configs" / "pipeline.yaml")
ev, g = cfg["evaluation"], cfg["geometry"]
c05, wdir, rdir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
fstep = int(sys.argv[4]) if len(sys.argv) > 4 else 2
delta = yaml.safe_load(open(ROOT / "datasets" / "robot_20261125_camera.yaml"))["pooled"]
dp, dr = delta["camera_delta_pitch_deg"], delta["camera_delta_roll_deg"]
FLOOR_Z, LIDAR_Z = -0.01, g["lidar_height_m"] - 0.01
T_BL = np.eye(4)
T_BL[2, 3] = LIDAR_Z                                                         # LiDAR in the base frame: 0.122 m above base_link, no horizontal offset
NAMES = ("1_model_scale", "2_floor_scale", "3_pose_scale")
rows = {n: [] for n in NAMES}                                                # one row per (window, frame)
winrows = []

for name in sorted(p.name for p in wdir.iterdir() if p.is_dir()):
    meta = json.load(open(wdir / name / "windows.json"))
    rec = extract_recording(str(rdir / name / "bag"), "/mecanumbot/camera/image/compressed", "/mecanumbot/scan", skip_start=1.0, skip_end=1.0, identity_map=True)
    for w in meta["windows"]:
        fr = [rec.frames[i] for i in w["frame_indices"]]
        T_bo = [corrected_T_base_optical(f.T_base_optical, dp, dr) for f in fr]
        robot = np.array([f.T_map_base @ t for f, t in zip(fr, T_bo)])
        z = np.load(c05 / name / f"window_{w['window']:03d}.npz")
        world, fid, lower = unproject_window(z["depth"], z["conf"], z["K"], z["c2w"])
        s_floor, n_floor = floor_scale(lower, [g["camera_height_m"]] * len(T_bo), [t[:3, :3].T @ np.array([0, 0, 1.0]) for t in T_bo])
        var = sim3_variants(z["c2w"], robot, s_floor, cfg["scale_pose"]["min_spread_m"])
        winrows.append({"recording": name, "window": w["window"], "s_floor": None if s_floor is None else round(s_floor, 3), "floor_frames": n_floor,
                        "s_pose": None if var["3_pose_scale"] is None else round(var["3_pose_scale"][0], 3)})
        for vn in NAMES:
            if var[vn] is None:
                continue
            s, R, t = var[vn]
            pm = s * world @ R.T + t
            for k in range(0, len(fr), fstep):
                T_ml = fr[k].T_map_base @ T_BL
                inv = np.linalg.inv(T_ml)
                zl = pm @ inv[2, :3] + inv[2, 3]
                sel = np.abs(zl) <= ev["slab_half_m"]
                pl = np.c_[pm[sel] @ inv[:2, :3].T + inv[:2, 3], zl[sel]]
                m = slab_agreement(pl, fr[k].scan.ranges, fr[k].scan.angle_min, fr[k].scan.angle_increment, ev["slab_half_m"], ev["min_range_m"], ev["tolerance"])
                inv_b = np.linalg.inv(fr[k].T_map_base)
                pb = pm @ inv_b[:3, :3].T + inv_b[:3, 3]
                near = np.hypot(pb[:, 0], pb[:, 1]) < 3.0
                fl = floor_stats(pb[near], FLOOR_Z, ev["floor_tol_m"])
                rows[vn].append({"rec": name, "win": w["window"], "hit": m["hit_rate"], "cov": m["coverage"], "hit_cov": (m["hit_rate"] / m["coverage"]) if m["coverage"] > 0 else float("nan"), "med": m["median_ratio"], "n_beams": m["n_beams"],
                                 "floor_med": fl["median_offset_m"], "floor_iqr": fl["iqr_m"], "below": fl["below_floor_fraction"]})
    print(name, "done", flush=True)

res = {"frame_step": fstep, "slab_half_m": ev["slab_half_m"], "tolerance": ev["tolerance"], "camera_delta_deg": [dp, dr], "windows": winrows, "variants": {}}
for vn in NAMES:
    R = rows[vn]
    entry = {"n_frame_evaluations": len(R)}
    for scope, sel in (("all", R), *[(r, [x for x in R if x["rec"] == r]) for r in sorted({x["rec"] for x in R})]):
        hit = np.array([x["hit"] for x in sel])
        med = np.array([x["med"] for x in sel])
        e, lo, hi = bootstrap_ci(hit, np.mean, ev["bootstrap_n"])
        hc = np.array([x["hit_cov"] for x in sel])
        ec, loc, hic = bootstrap_ci(hc, np.mean, ev["bootstrap_n"])
        entry[scope] = {"n": len(sel), "hit_rate_mean": round(e, 3), "hit_rate_ci95": [round(lo, 3), round(hi, 3)],
                        "hit_rate_among_covered_mean": round(ec, 3), "hit_rate_among_covered_ci95": [round(loc, 3), round(hic, 3)], "coverage_mean": round(float(np.mean([x["cov"] for x in sel])), 3),
                        "median_ratio_median": round(float(np.nanmedian(med)), 3), "median_ratio_ci95": [round(v, 3) for v in bootstrap_ci(med, np.nanmedian, ev["bootstrap_n"])[1:]],
                        "floor_offset_median_m": round(float(np.nanmedian([x["floor_med"] for x in sel])), 3), "floor_iqr_median_m": round(float(np.nanmedian([x["floor_iqr"] for x in sel])), 3),
                        "below_floor_fraction_median": round(float(np.nanmedian([x["below"] for x in sel])), 3)}
    res["variants"][vn] = entry
    print(vn, json.dumps(entry["all"]), flush=True)
print(write_report("c03_baselines", res, cfg, ROOT, ROOT / "reports")[0].name)
