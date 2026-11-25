"""Diagnosis of the gap between the floor scale (baseline 2) and the pose scale (baseline 3).
(a) cloud/LiDAR range ratio as a function of the LiDAR range, for both placements: a depth that is not a scaled copy of the world shows as a trend;
(b) per window the "LiDAR-implied" scale  s_implied = s_baseline / median(ratio)  for both baselines: if the two agree, the LiDAR says which scale is right;
(c) the pose/floor scale ratio against path length, turning and the window's mean LiDAR range.
usage: c03_diag_scale.py <c05_dir> <windows_dir> <recordings_dir> [frame_step]"""
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from d3p.c01_contract.extract import extract_recording  # noqa: E402
from d3p.c02_geometry import corrected_T_base_optical  # noqa: E402
from d3p.c03_evaluation import slab_agreement  # noqa: E402
from d3p.c03_evaluation.baselines import floor_scale, sim3_variants, unproject_window  # noqa: E402
from d3p.c06_pose_scale import path_length  # noqa: E402
from d3p.common.config import load_config  # noqa: E402
from d3p.common.reporting import write_report  # noqa: E402

cfg = load_config(ROOT / "configs" / "pipeline.yaml")
ev, g = cfg["evaluation"], cfg["geometry"]
c05, wdir, rdir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
fstep = int(sys.argv[4]) if len(sys.argv) > 4 else 4
delta = yaml.safe_load(open(ROOT / "datasets" / "robot_20261125_camera.yaml"))["pooled"]
dp, dr = delta["camera_delta_pitch_deg"], delta["camera_delta_roll_deg"]
FLOOR_Z, LIDAR_Z = -0.01, g["lidar_height_m"] - 0.01
T_BL = np.eye(4)
T_BL[2, 3] = LIDAR_Z
BINS = [0.25, 1.0, 1.5, 2.0, 3.0, 4.5, 100.0]
pairs = {"2_floor_scale": [], "3_pose_scale": []}          # (lidar range, ratio) over all beams
wins = []

for name in sorted(p.name for p in wdir.iterdir() if p.is_dir()):
    meta = json.load(open(wdir / name / "windows.json"))
    rec = extract_recording(str(rdir / name / "bag"), "/mecanumbot/camera/image/compressed", "/mecanumbot/scan", skip_start=1.0, skip_end=1.0, identity_map=True)
    for w in meta["windows"]:
        fr = [rec.frames[i] for i in w["frame_indices"]]
        T_bo = [corrected_T_base_optical(f.T_base_optical, dp, dr) for f in fr]
        robot = np.array([f.T_map_base @ t for f, t in zip(fr, T_bo)])
        z = np.load(c05 / name / f"window_{w['window']:03d}.npz")
        world, fid, lower = unproject_window(z["depth"], z["conf"], z["K"], z["c2w"])
        s_floor, _ = floor_scale(lower, [g["camera_height_m"]] * len(T_bo), [t[:3, :3].T @ np.array([0, 0, 1.0]) for t in T_bo])
        var = sim3_variants(z["c2w"], robot, s_floor, cfg["scale_pose"]["min_spread_m"])
        row = {"recording": name, "window": w["window"], "s_floor": s_floor, "s_pose": var["3_pose_scale"][0], "robot_path_m": path_length(robot[:, :3, 3]),
               "yaw_turn_deg": float(np.degrees(np.sum(np.abs(np.diff(np.unwrap([np.arctan2(f.T_map_base[1, 0], f.T_map_base[0, 0]) for f in fr])))))), "med": {}}
        allr = []
        for vn in pairs:
            s, R, t = var[vn]
            pm = s * world @ R.T + t
            ratios = []
            for k in range(0, len(fr), fstep):
                inv = np.linalg.inv(fr[k].T_map_base @ T_BL)
                zl = pm @ inv[2, :3] + inv[2, 3]
                sel = np.abs(zl) <= ev["slab_half_m"]
                pl = np.c_[pm[sel] @ inv[:2, :3].T + inv[:2, 3], zl[sel]]
                m = slab_agreement(pl, fr[k].scan.ranges, fr[k].scan.angle_min, fr[k].scan.angle_increment, ev["slab_half_m"], ev["min_range_m"], ev["tolerance"])
                ok = np.isfinite(m["ratios"])
                rng_b = np.asarray(fr[k].scan.ranges)[m["beam_index"]][ok]
                pairs[vn] += list(zip(rng_b, m["ratios"][ok]))
                ratios += list(m["ratios"][ok])
                allr += list(rng_b)
            row["med"][vn] = float(np.median(ratios)) if ratios else None
        row["mean_lidar_range_m"] = float(np.mean(allr)) if allr else None
        wins.append(row)
    print(name, "done", flush=True)

res = {"range_bins_m": BINS, "ratio_by_range": {}, "windows": []}
for vn, pr in pairs.items():
    a = np.array(pr)
    res["ratio_by_range"][vn] = [{"range": f"{lo}-{hi}", "n": int(((a[:, 0] >= lo) & (a[:, 0] < hi)).sum()),
                                  "median_ratio": round(float(np.median(a[(a[:, 0] >= lo) & (a[:, 0] < hi), 1])), 3) if ((a[:, 0] >= lo) & (a[:, 0] < hi)).sum() > 20 else None}
                                 for lo, hi in zip(BINS[:-1], BINS[1:])]
imp = []
for r in wins:
    if r["med"]["2_floor_scale"] and r["med"]["3_pose_scale"]:
        sf, sp = r["s_floor"] / r["med"]["2_floor_scale"], r["s_pose"] / r["med"]["3_pose_scale"]
        imp.append((r["recording"], r["window"], r["s_floor"], r["s_pose"], sf, sp, r["robot_path_m"], r["yaw_turn_deg"], r["mean_lidar_range_m"]))
        res["windows"].append({"recording": r["recording"], "window": r["window"], "s_floor": round(r["s_floor"], 3), "s_pose": round(r["s_pose"], 3),
                               "s_implied_by_lidar_from_floor_placement": round(sf, 3), "s_implied_by_lidar_from_pose_placement": round(sp, 3),
                               "pose_over_floor": round(r["s_pose"] / r["s_floor"], 3), "robot_path_m": round(r["robot_path_m"], 2), "turn_deg": round(r["yaw_turn_deg"]),
                               "mean_lidar_range_m": round(r["mean_lidar_range_m"], 2)})
A = np.array([x[2:] for x in imp], float)
sfl, spo, sif, sip, path, turn, rng = A.T
res["summary"] = {"windows": len(A), "pose_over_floor_median": round(float(np.median(spo / sfl)), 3), "pose_over_floor_iqr": [round(float(v), 3) for v in np.percentile(spo / sfl, [25, 75])],
                  "implied_over_floor_median": round(float(np.median(sif / sfl)), 3), "implied_over_pose_median": round(float(np.median(sip / spo)), 3),
                  "implied_from_floor_vs_from_pose_median_ratio": round(float(np.median(sif / sip)), 3),
                  "corr_pose_over_floor_with": {"robot_path": round(float(np.corrcoef(spo / sfl, path)[0, 1]), 2), "turn_deg": round(float(np.corrcoef(spo / sfl, turn)[0, 1]), 2),
                                                "mean_lidar_range": round(float(np.corrcoef(spo / sfl, rng)[0, 1]), 2)},
                  "windows_where_implied_is_closer_to_pose": int(np.sum(np.abs(np.log(sif / spo)) < np.abs(np.log(sif / sfl))))}
print(json.dumps(res["ratio_by_range"], indent=1))
print(json.dumps(res["summary"], indent=1))
print(write_report("c03_diag_scale", res, cfg, ROOT, ROOT / "reports")[0].name)
