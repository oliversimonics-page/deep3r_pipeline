"""C7: the v1 chain on the three recordings. Per recording: Sim(3) per window (slam_toolbox poses, gates from the config), owner rule, filtered map-frame cloud,
then the C3 yardstick on the WHOLE cloud against every 2nd keyframe's LiDAR scan. Writes the clouds (int16 centimetres) and the report.
usage: c07_run.py <c05_dir> <windows_dir> <recordings_dir> <slam_dir> <out_dir>"""
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from d3p.c01_contract.extract import extract_recording  # noqa: E402
from d3p.c03_evaluation import bootstrap_ci, floor_stats, slab_agreement  # noqa: E402
from d3p.c07_placement.chain import build_recording_cloud, cloud_digest  # noqa: E402
from d3p.common.config import load_config  # noqa: E402
from d3p.common.reporting import write_report  # noqa: E402

cfg = load_config(ROOT / "configs" / "pipeline.yaml")
ev, g, pl, sp = cfg["evaluation"], cfg["geometry"], cfg["placement"], cfg["scale_pose"]
c05, wdir, rdir, sdir, out = (Path(a) for a in sys.argv[1:6])
out.mkdir(parents=True, exist_ok=True)
d = yaml.safe_load(open(ROOT / "datasets" / "robot_20261125_camera.yaml"))["pooled"]
dp, dr = d["camera_delta_pitch_deg"], d["camera_delta_roll_deg"]
LIDAR_Z, FLOOR_Z = g["lidar_height_m"] - 0.01, -0.01
BINS = [0.25, 1.0, 1.5, 2.0, 3.0, 4.5, 100.0]
res = {"config": {"placement": pl, "scale_pose": sp}, "recordings": {}}
all_rec = []

for name in sorted(p.name for p in wdir.iterdir() if p.is_dir()):
    meta = json.load(open(wdir / name / "windows.json"))
    rec = extract_recording(str(rdir / name / "bag"), "/mecanumbot/camera/image/compressed", "/mecanumbot/scan", tf_bag=str(sdir / ("slam_tf_" + name[-4:])), skip_start=1.0, skip_end=1.0)
    built = build_recording_cloud(rec, meta["windows"], c05, name, cfg, (dp, dr))
    P, F, winrows, owners = built["points"], built["frame"], built["windows"], built["owners"]
    q = np.round(P * 100).astype(np.int16)
    np.savez_compressed(out / f"{name}_cloud.npz", cm=q, frame=F.astype(np.int16))
    sha = cloud_digest(P, F)
    # evaluation of the whole cloud against the LiDAR scans of the owned keyframes (every 2nd)
    slab = np.abs(P[:, 2] - LIDAR_Z) <= ev["slab_half_m"] + 0.02
    P_slab = P[slab]
    P_floor = P[(P[:, 2] >= FLOOR_Z - 0.31) & (P[:, 2] <= FLOOR_Z + 0.11)]
    rows, floors = [], []
    own_frames = sorted(owners)
    for f in own_frames[::2]:
        fr = rec.frames[f]
        T = fr.T_map_base
        inv = np.linalg.inv(T)
        pb = P_slab @ inv[:3, :3].T + inv[:3, 3]                         # slab points in the base frame; LiDAR frame = base shifted by LIDAR_Z
        pl_pts = np.c_[pb[:, :2], pb[:, 2] - LIDAR_Z]
        m = slab_agreement(pl_pts, fr.scan.ranges, fr.scan.angle_min, fr.scan.angle_increment, ev["slab_half_m"], ev["min_range_m"], ev["tolerance"])
        m1 = slab_agreement(pl_pts, fr.scan.ranges, fr.scan.angle_min, fr.scan.angle_increment, ev["slab_half_m"], ev["min_range_m"], ev["tolerance"], quantile=0.2)
        rng_b = np.asarray(fr.scan.ranges)[m["beam_index"]]
        rows.append(np.c_[rng_b, m["ratios"], np.full(len(rng_b), f), m1["ratios"]])
        pf = P_floor @ inv[:3, :3].T + inv[:3, 3]
        near = np.hypot(pf[:, 0], pf[:, 1]) < 3.0
        floors.append(floor_stats(pf[near], FLOOR_Z, ev["floor_tol_m"]))
    R = np.concatenate(rows)
    cov = np.isfinite(R[:, 1])
    err = np.abs(R[cov, 1] - 1)
    per_frame_hit = [float((np.abs(r[np.isfinite(r[:, 1]), 1] - 1) <= 0.10).mean()) if np.isfinite(r[:, 1]).any() else np.nan for r in rows]
    e, lo, hi = bootstrap_ci(per_frame_hit, np.mean, ev["bootstrap_n"])
    entry = {"windows": winrows, "valid_windows": int(sum(w["valid"] for w in winrows)), "windows_total": len(winrows), "points": int(len(P)), "cloud_sha": sha, "keyframes_with_owner": len(own_frames),
             "evaluation": {"frames_evaluated": len(rows), "coverage": round(float(cov.mean()), 3), "hit_5pct": round(float((err <= 0.05).mean()), 3), "hit_10pct": round(float((err <= 0.10).mean()), 3),
                            "hit_20pct": round(float((err <= 0.20).mean()), 3), "hit_10pct_per_frame_mean_ci95": [round(e, 3), round(lo, 3), round(hi, 3)], "median_ratio": round(float(np.median(R[cov, 1])), 3),
                            "abs_err_cm_quantiles_50_75_90": [round(float(v), 1) for v in 100 * np.percentile(err * R[cov, 0], [50, 75, 90])],
                            "floor_offset_median_m": round(float(np.nanmedian([x["median_offset_m"] for x in floors])), 3), "floor_iqr_median_m": round(float(np.nanmedian([x["iqr_m"] for x in floors])), 3),
                            "below_floor_median": round(float(np.nanmedian([x["below_floor_fraction"] for x in floors])), 3),
                            "by_range": []}}
    for lo_r, hi_r in zip(BINS[:-1], BINS[1:]):
        a = (R[:, 0] >= lo_r) & (R[:, 0] < hi_r)
        c = a & cov
        entry["evaluation"]["by_range"].append({"range_m": f"{lo_r}-{hi_r}", "beams": int(a.sum()), "coverage": round(float(c.sum() / max(a.sum(), 1)), 3),
                                                "median_ratio": round(float(np.median(R[c, 1])), 3) if c.sum() > 20 else None,
                                                "hit_10pct": round(float((np.abs(R[c, 1] - 1) <= 0.10).mean()), 3) if c.sum() > 20 else None,
                                                "median_abs_err_cm": round(float(100 * np.median(np.abs(R[c, 1] - 1) * R[c, 0])), 1) if c.sum() > 20 else None})
    E1 = R[:, 3]
    c1 = np.isfinite(E1)
    e1 = np.abs(E1[c1] - 1)
    entry["evaluation_first_surface"] = {"coverage": round(float(c1.mean()), 3), "hit_5_10_20pct": [round(float((e1 <= t).mean()), 3) for t in (0.05, 0.10, 0.20)], "median_ratio": round(float(np.median(E1[c1])), 3),
                                       "abs_err_cm_quantiles_50_75_90": [round(float(v), 1) for v in 100 * np.percentile(e1 * R[c1, 0], [50, 75, 90])],
                                       "by_range": [{"range_m": f"{lo_r}-{hi_r}", "median_ratio": round(float(np.median(E1[(R[:, 0] >= lo_r) & (R[:, 0] < hi_r) & c1])), 3), "hit_10pct": round(float((np.abs(E1[(R[:, 0] >= lo_r) & (R[:, 0] < hi_r) & c1] - 1) <= 0.10).mean()), 3),
                                                    "median_abs_err_cm": round(float(100 * np.median(np.abs(E1[(R[:, 0] >= lo_r) & (R[:, 0] < hi_r) & c1] - 1) * R[(R[:, 0] >= lo_r) & (R[:, 0] < hi_r) & c1, 0])), 1)}
                                                   for lo_r, hi_r in zip(BINS[:-1], BINS[1:]) if ((R[:, 0] >= lo_r) & (R[:, 0] < hi_r) & c1).sum() > 20]}
    res["recordings"][name] = entry
    all_rec.append(R)
    print(name, {k: v for k, v in entry.items() if k != "windows"}, flush=True)

R = np.concatenate(all_rec)
cov = np.isfinite(R[:, 1])
err = np.abs(R[cov, 1] - 1)
near = cov & (R[:, 0] <= 3.0)
nearF = np.isfinite(R[:, 3]) & (R[:, 0] <= 3.0)
res["all_first_surface"] = {"coverage": round(float(np.isfinite(R[:, 3]).mean()), 3), "within_3m_hit_5_10_20pct": [round(float((np.abs(R[nearF, 3] - 1) <= t).mean()), 3) for t in (0.05, 0.10, 0.20)],
                           "within_3m_abs_err_cm_quantiles_50_75_90": [round(float(v), 1) for v in 100 * np.percentile(np.abs(R[nearF, 3] - 1) * R[nearF, 0], [50, 75, 90])], "within_3m_median_ratio": round(float(np.median(R[nearF, 3])), 3)}
print(json.dumps(res["all_first_surface"]), flush=True)
res["all"] = {"beams_evaluated": int(len(R)), "coverage": round(float(cov.mean()), 3), "hit_5_10_20pct_among_covered": [round(float((err <= t).mean()), 3) for t in (0.05, 0.10, 0.20)],
              "within_3m_hit_5_10_20pct": [round(float((np.abs(R[near, 1] - 1) <= t).mean()), 3) for t in (0.05, 0.10, 0.20)],
              "within_3m_abs_err_cm_quantiles_50_75_90": [round(float(v), 1) for v in 100 * np.percentile(np.abs(R[near, 1] - 1) * R[near, 0], [50, 75, 90])],
              "median_ratio": round(float(np.median(R[cov, 1])), 3), "within_3m_median_ratio": round(float(np.median(R[near, 1])), 3)}
print(json.dumps(res["all"]), flush=True)
print(write_report("c07_placement", res, cfg, ROOT, ROOT / "reports")[0].name)
