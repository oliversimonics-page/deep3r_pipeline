"""C6b evidence: pose scale from LiDAR-refined relative poses (chain of every 4th keyframe, ICP with scaled-odometry fallback) versus raw odometry, and the same
LiDAR-slice evaluation as the C3 baselines.
usage: c06_slam_report.py <c05_dir> <windows_dir> <recordings_dir> <slam_dir>   (slam_dir holds slam_tf_<name> TF bags from the offline slam_toolbox runs)"""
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
from d3p.c03_evaluation.baselines import floor_scale, unproject_window  # noqa: E402
from d3p.c06_pose_scale import fit_sim3  # noqa: E402
from d3p.c06_pose_scale.refine import planar_of, planar_to_4x4, refine_chain  # noqa: E402
from d3p.common.config import load_config  # noqa: E402
from d3p.common.reporting import write_report  # noqa: E402

cfg = load_config(ROOT / "configs" / "pipeline.yaml")
ev, g = cfg["evaluation"], cfg["geometry"]
c05, wdir, rdir, sdir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
STRIDE = 4
delta = yaml.safe_load(open(ROOT / "datasets" / "robot_20261125_camera.yaml"))["pooled"]
dp, dr = delta["camera_delta_pitch_deg"], delta["camera_delta_roll_deg"]
FLOOR_Z = -0.01
T_BL = np.eye(4)
T_BL[2, 3] = g["lidar_height_m"] - 0.01
VARS = ("raw_odometry", "lidar_refined", "slam_toolbox", "floor")
rows = {v: [] for v in VARS}
wins = []

for name in sorted(p.name for p in wdir.iterdir() if p.is_dir()):
    meta = json.load(open(wdir / name / "windows.json"))
    rec = extract_recording(str(rdir / name / "bag"), "/mecanumbot/camera/image/compressed", "/mecanumbot/scan", skip_start=1.0, skip_end=1.0, identity_map=True)
    rec_s = extract_recording(str(rdir / name / "bag"), "/mecanumbot/camera/image/compressed", "/mecanumbot/scan", tf_bag=str(sdir / ("slam_tf_" + name[-4:])), skip_start=1.0, skip_end=1.0)
    assert len(rec_s.frames) == len(rec.frames)
    for w in meta["windows"]:
        fr = [rec.frames[i] for i in w["frame_indices"]]
        T_bo = [corrected_T_base_optical(f.T_base_optical, dp, dr) for f in fr]
        z = np.load(c05 / name / f"window_{w['window']:03d}.npz")
        scans = [(f.scan.ranges, f.scan.angle_min, f.scan.angle_increment) for f in fr]
        ch = refine_chain(scans, [planar_of(f.T_map_base) for f in fr], stride=STRIDE)
        ci = ch["indices"]
        base_raw = [fr[i].T_map_base for i in ci]
        base_ref = [planar_to_4x4(T, fr[i].T_map_base[2, 3]) for i, T in zip(ci, ch["poses"])]
        model = z["c2w"][ci]
        raw = fit_sim3(model, np.array([b @ T_bo[i] for b, i in zip(base_raw, ci)]), cfg["scale_pose"]["min_spread_m"])
        ref = fit_sim3(model, np.array([b @ T_bo[i] for b, i in zip(base_ref, ci)]), cfg["scale_pose"]["min_spread_m"])
        base_slam = [rec_s.frames[w["frame_indices"][i]].T_map_base for i in ci]
        sl = fit_sim3(model, np.array([b @ T_bo[i] for b, i in zip(base_slam, ci)]), cfg["scale_pose"]["min_spread_m"])
        world, fid, lower = unproject_window(z["depth"], z["conf"], z["K"], z["c2w"])
        s_floor, _ = floor_scale(lower, [g["camera_height_m"]] * len(T_bo), [t[:3, :3].T @ np.array([0, 0, 1.0]) for t in T_bo])
        wins.append({"recording": name, "window": w["window"], "icp_pairs_accepted": f"{sum(ch['accepted'])}/{len(ch['accepted'])}", "odom_over_icp_factor_k": round(ch["factor"], 3),
                     "s_pose_raw": round(raw["s_A"], 3) if raw["valid"] else None, "s_pose_refined": round(ref["s_A"], 3) if ref["valid"] else None, "s_pose_slam": round(sl["s_A"], 3) if sl["valid"] else None, "s_floor": round(s_floor, 3) if s_floor else None})
        if not (raw["valid"] and ref["valid"] and sl["valid"] and s_floor):
            continue
        # placement of the cloud per variant: rotation and translation of the fit, scale as named; evaluation poses are the matching base poses of the chain frames
        place = {"raw_odometry": (raw["s_A"], raw["R"], raw["t"], base_raw), "lidar_refined": (ref["s_A"], ref["R"], ref["t"], base_ref), "slam_toolbox": (sl["s_A"], sl["R"], sl["t"], base_slam)}
        Rr, cr, cm = ref["R"], np.array([b @ T_bo[i] for b, i in zip(base_ref, ci)])[:, :3, 3].mean(0), model[:, :3, 3].mean(0)
        place["floor"] = (s_floor, Rr, cr - s_floor * Rr @ cm, base_ref)
        for vn, (s, R, t, bases) in place.items():
            pm = s * world @ R.T + t
            for base, i in zip(bases, ci):
                inv = np.linalg.inv(base @ T_BL)
                zl = pm @ inv[2, :3] + inv[2, 3]
                sel = np.abs(zl) <= ev["slab_half_m"]
                pl = np.c_[pm[sel] @ inv[:2, :3].T + inv[:2, 3], zl[sel]]
                m = slab_agreement(pl, fr[i].scan.ranges, fr[i].scan.angle_min, fr[i].scan.angle_increment, ev["slab_half_m"], ev["min_range_m"], ev["tolerance"])
                ib = np.linalg.inv(base)
                pb = pm @ ib[:3, :3].T + ib[:3, 3]
                fl = floor_stats(pb[np.hypot(pb[:, 0], pb[:, 1]) < 3.0], FLOOR_Z, ev["floor_tol_m"])
                rows[vn].append({"rec": name, "hit_cov": (m["hit_rate"] / m["coverage"]) if m["coverage"] > 0 else float("nan"), "med": m["median_ratio"],
                                 "floor_med": fl["median_offset_m"], "below": fl["below_floor_fraction"]})
    print(name, "done", flush=True)

res = {"stride": STRIDE, "windows": wins, "variants": {}}
for vn in VARS:
    R = rows[vn]
    hc = np.array([x["hit_cov"] for x in R])
    med = np.array([x["med"] for x in R])
    e, lo, hi = bootstrap_ci(hc, np.mean, ev["bootstrap_n"])
    res["variants"][vn] = {"n": len(R), "hit_among_covered": round(e, 3), "hit_ci95": [round(lo, 3), round(hi, 3)], "median_ratio": round(float(np.nanmedian(med)), 3),
                           "median_ratio_ci95": [round(v, 3) for v in bootstrap_ci(med, np.nanmedian, ev["bootstrap_n"])[1:]],
                           "floor_offset_m": round(float(np.nanmedian([x["floor_med"] for x in R])), 3), "below_floor_median": round(float(np.nanmedian([x["below"] for x in R])), 3)}
    print(vn, res["variants"][vn], flush=True)
ok = [w for w in wins if w["s_pose_raw"] and w["s_pose_refined"] and w["s_pose_slam"] and w["s_floor"]]
a = np.array([[w["s_pose_raw"], w["s_pose_refined"], w["s_floor"], w["odom_over_icp_factor_k"], w["s_pose_slam"]] for w in ok])
res["summary"] = {"windows": len(ok), "refined_over_raw_median": round(float(np.median(a[:, 1] / a[:, 0])), 3), "refined_over_raw_iqr": [round(float(v), 3) for v in np.percentile(a[:, 1] / a[:, 0], [25, 75])],
                  "refined_over_floor_median": round(float(np.median(a[:, 1] / a[:, 2])), 3), "refined_over_floor_iqr": [round(float(v), 3) for v in np.percentile(a[:, 1] / a[:, 2], [25, 75])],
                  "raw_over_floor_median": round(float(np.median(a[:, 0] / a[:, 2])), 3), "k_median": round(float(np.median(a[:, 3])), 3), "slam_over_refined_median": round(float(np.median(a[:, 4] / a[:, 1])), 3), "slam_over_refined_iqr": [round(float(v), 3) for v in np.percentile(a[:, 4] / a[:, 1], [25, 75])], "slam_over_raw_median": round(float(np.median(a[:, 4] / a[:, 0])), 3), "slam_over_floor_median": round(float(np.median(a[:, 4] / a[:, 2])), 3),
                  "s_pose_refined_cv": round(float(a[:, 1].std() / a[:, 1].mean()), 3), "pairs_accepted_total": f"{sum(int(w['icp_pairs_accepted'].split('/')[0]) for w in wins)}/{sum(int(w['icp_pairs_accepted'].split('/')[1]) for w in wins)}"}
print(json.dumps(res["summary"], indent=1))
print(write_report("c06_slam_pose_scale", res, cfg, ROOT, ROOT / "reports")[0].name)
