"""C7 entry check with slam_toolbox poses: everything that decides whether placing the windows into the map frame is meaningful.
 1. scale/placement error distribution per beam and per window (slab method), tolerance bands 5/10/20 %, error in cm, by LiDAR range;
 2. the filter variants of the cloud (confidence quantile, depth cut-off) against the range collapse beyond 3 m;
 3. rotation residual of the pose fit (yaw part / tilt part), against the turning rate;
 4. consistency of neighbouring windows on the frames they share (scaled depth ratio and 3-D placement difference of the same pixels).
usage: c07_entry_check.py <c05_dir> <windows_dir> <recordings_dir> <slam_dir> [part ...]   (parts: 1 2 3 4; default all)"""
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
from d3p.c03_evaluation.baselines import unproject_window  # noqa: E402
from d3p.c06_pose_scale import fit_sim3, rotation_angle_deg  # noqa: E402
from d3p.common.config import load_config  # noqa: E402
from d3p.common.reporting import write_report  # noqa: E402

cfg = load_config(ROOT / "configs" / "pipeline.yaml")
ev, g = cfg["evaluation"], cfg["geometry"]
c05, wdir, rdir, sdir = (Path(a) for a in sys.argv[1:5])
parts = {int(a) for a in sys.argv[5:]} or {1, 2, 3, 4}
d = yaml.safe_load(open(ROOT / "datasets" / "robot_20261125_camera.yaml"))["pooled"]
dp, dr = d["camera_delta_pitch_deg"], d["camera_delta_roll_deg"]
T_BL = np.eye(4)
T_BL[2, 3] = g["lidar_height_m"] - 0.01
BINS = [0.25, 1.0, 1.5, 2.0, 3.0, 4.5, 100.0]
VARIANTS = {"baseline (conf 30 %, depth 99 %)": (0.30, 0.99), "no confidence filter, depth 99 %": (0.0, 0.99), "conf 30 %, no depth cut": (0.30, 1.0), "no filter at all": (0.0, 1.0)}


def windows():
    for name in sorted(p.name for p in wdir.iterdir() if p.is_dir()):
        meta = json.load(open(wdir / name / "windows.json"))
        b = str(rdir / name / "bag")
        rec_s = extract_recording(b, "/mecanumbot/camera/image/compressed", "/mecanumbot/scan", tf_bag=str(sdir / ("slam_tf_" + name[-4:])), skip_start=1.0, skip_end=1.0)
        for w in meta["windows"]:
            fr = [rec_s.frames[i] for i in w["frame_indices"]]
            T_bo = [corrected_T_base_optical(f.T_base_optical, dp, dr) for f in fr]
            z = np.load(c05 / name / f"window_{w['window']:03d}.npz")
            robot = np.array([f.T_map_base @ t for f, t in zip(fr, T_bo)])
            fit = fit_sim3(z["c2w"], robot, cfg["scale_pose"]["min_spread_m"])
            yield name, w, fr, T_bo, z, robot, fit


def evaluate(fr, fit, world, fstep=4):
    """Per-beam records (range, ratio or NaN) of the placed cloud over every fstep-th frame of the window."""
    s, R, t = fit["s_A"], fit["R"], fit["t"]
    pm = s * world @ R.T + t
    out = []
    for k in range(0, len(fr), fstep):
        inv = np.linalg.inv(fr[k].T_map_base @ T_BL)
        zl = pm @ inv[2, :3] + inv[2, 3]
        sel = np.abs(zl) <= ev["slab_half_m"]
        pl = np.c_[pm[sel] @ inv[:2, :3].T + inv[:2, 3], zl[sel]]
        m = slab_agreement(pl, fr[k].scan.ranges, fr[k].scan.angle_min, fr[k].scan.angle_increment, ev["slab_half_m"], ev["min_range_m"], ev["tolerance"])
        out.append(np.c_[np.asarray(fr[k].scan.ranges)[m["beam_index"]], m["ratios"]])
    return np.concatenate(out)


def summarise(rec):
    """rec: (N, 2) array of (LiDAR range, ratio or NaN) over all valid beams."""
    cov = np.isfinite(rec[:, 1])
    r, q = rec[cov, 0], rec[cov, 1]
    err = np.abs(q - 1)
    out = {"beams": int(len(rec)), "coverage": round(float(cov.mean()), 3), "hit_5pct": round(float((err <= 0.05).mean()), 3), "hit_10pct": round(float((err <= 0.10).mean()), 3),
           "hit_20pct": round(float((err <= 0.20).mean()), 3), "rel_err_quantiles_50_75_90": [round(float(v), 3) for v in np.percentile(err, [50, 75, 90])],
           "abs_err_cm_quantiles_50_75_90": [round(float(v), 1) for v in 100 * np.percentile(np.abs(q - 1) * r, [50, 75, 90])], "median_ratio": round(float(np.median(q)), 3), "by_range": []}
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        a = (rec[:, 0] >= lo) & (rec[:, 0] < hi)
        c = a & cov
        out["by_range"].append({"range_m": f"{lo}-{hi}", "beams": int(a.sum()), "coverage": round(float(c.sum() / max(a.sum(), 1)), 3),
                                "median_ratio": round(float(np.median(rec[c, 1])), 3) if c.sum() > 20 else None,
                                "hit_10pct": round(float((np.abs(rec[c, 1] - 1) <= 0.10).mean()), 3) if c.sum() > 20 else None,
                                "median_abs_err_cm": round(float(100 * np.median(np.abs(rec[c, 1] - 1) * rec[c, 0])), 1) if c.sum() > 20 else None})
    return out


res = {"pose_source": "slam_toolbox (offline, 200-beam resampled scans)", "fit_frames": "all 32 keyframes of the window"}
store = {v: [] for v in VARIANTS}
perwin, rotrows, shared = [], [], {}
for name, w, fr, T_bo, z, robot, fit in windows():
    row = {"recording": name[-4:], "window": w["window"], "valid": fit["valid"], "s_A": None if not fit["valid"] else round(fit["s_A"], 3), "spread_m": round(fit["spread_m"], 2)}
    if not fit["valid"]:
        perwin.append(row)
        continue
    if 1 in parts or 2 in parts:
        for vn, (cq, dq) in VARIANTS.items():
            if vn != "baseline (conf 30 %, depth 99 %)" and 2 not in parts:
                continue
            world, _, _ = unproject_window(z["depth"], z["conf"], z["K"], z["c2w"], conf_q=cq, depth_q=dq)
            rec = evaluate(fr, fit, world)
            store[vn].append(rec)
            if vn.startswith("baseline"):
                cov = np.isfinite(rec[:, 1])
                row["median_ratio"] = round(float(np.median(rec[cov, 1])), 3) if cov.sum() > 10 else None
                row["hit_10pct_among_covered"] = round(float((np.abs(rec[cov, 1] - 1) <= 0.10).mean()), 3) if cov.sum() > 10 else None
                row["median_abs_err_cm"] = round(float(100 * np.median(np.abs(rec[cov, 1] - 1) * rec[cov, 0])), 1) if cov.sum() > 10 else None
    if 3 in parts:
        Rr = robot[:, :3, :3]
        Rm = z["c2w"][:, :3, :3]
        res_R = np.einsum("ij,sjk,slk->sil", fit["R"], Rm, Rr)
        yaw = np.degrees(np.arctan2(res_R[:, 1, 0], res_R[:, 0, 0]))
        tilt = np.degrees(np.arccos(np.clip(res_R[:, 2, 2], -1, 1)))
        yawb = np.unwrap([np.arctan2(f.T_map_base[1, 0], f.T_map_base[0, 0]) for f in fr])
        tt = np.array([f.t for f in fr])
        rate = float(np.degrees(np.sum(np.abs(np.diff(yawb)))) / (tt[-1] - tt[0]))
        rotrows.append({"recording": name[-4:], "window": w["window"], "rot_resid_median": round(float(np.median(fit["rot_residual_deg"])), 2), "rot_resid_p95": round(float(np.percentile(fit["rot_residual_deg"], 95)), 2),
                        "yaw_part_median_abs": round(float(np.median(np.abs(yaw))), 2), "tilt_part_median": round(float(np.median(tilt)), 2), "tilt_part_p95": round(float(np.percentile(tilt, 95)), 2), "turn_rate_deg_s": round(rate, 1)})
    if 4 in parts:
        shared[(name, w["window"])] = {"idx": list(w["frame_indices"]), "s": fit["s_A"], "R": fit["R"], "t": fit["t"], "c2w": z["c2w"], "K": z["K"], "depth": z["depth"], "conf": z["conf"]}
    perwin.append(row)
    print(name[-4:], w["window"], row, flush=True)
res["windows"] = perwin

if 1 in parts:
    res["part1_error_distribution"] = summarise(np.concatenate(store["baseline (conf 30 %, depth 99 %)"]))
    mr = np.array([r["median_ratio"] for r in perwin if r.get("median_ratio")])
    ae = np.array([r["median_abs_err_cm"] for r in perwin if r.get("median_abs_err_cm") is not None])
    res["part1_per_window"] = {"windows": int(len(mr)), "median_ratio_quantiles_min_25_50_75_max": [round(float(v), 3) for v in np.percentile(mr, [0, 25, 50, 75, 100])],
                               "windows_with_|ratio-1|>10pct": int(np.sum(np.abs(mr - 1) > 0.10)), "windows_with_|ratio-1|>20pct": int(np.sum(np.abs(mr - 1) > 0.20)),
                               "median_abs_err_cm_quantiles_50_90_max": [round(float(v), 1) for v in np.percentile(ae, [50, 90, 100])]}
    print(json.dumps(res["part1_error_distribution"], indent=1), json.dumps(res["part1_per_window"]), flush=True)
if 2 in parts:
    res["part2_filter_variants"] = {vn: summarise(np.concatenate(v)) for vn, v in store.items() if v}
    for vn, s in res["part2_filter_variants"].items():
        print(vn, "| hit10", s["hit_10pct"], "cov", s["coverage"], "| ratio by range:", [(b["range_m"], b["median_ratio"], b["coverage"]) for b in s["by_range"]], flush=True)
if 3 in parts:
    res["part3_rotation"] = {"windows": rotrows, "rot_resid_median_of_medians": round(float(np.median([r["rot_resid_median"] for r in rotrows])), 2),
                             "rot_resid_p95_quantiles_50_90_max": [round(float(v), 2) for v in np.percentile([r["rot_resid_p95"] for r in rotrows], [50, 90, 100])],
                             "yaw_part_median_of_medians": round(float(np.median([r["yaw_part_median_abs"] for r in rotrows])), 2), "tilt_part_median_of_medians": round(float(np.median([r["tilt_part_median"] for r in rotrows])), 2),
                             "corr_rot_resid_median_with_turn_rate": round(float(np.corrcoef([r["rot_resid_median"] for r in rotrows], [r["turn_rate_deg_s"] for r in rotrows])[0, 1]), 2)}
    print(json.dumps({k: v for k, v in res["part3_rotation"].items() if k != "windows"}), flush=True)


def unproject_map(win, k, step=16, conf_q=0.30):
    depth, conf, K = win["depth"][k].astype(np.float32), win["conf"][k].astype(np.float32), win["K"][k]
    H, W = depth.shape
    v, u = np.mgrid[0:H:step, 0:W:step]
    dd, cc = depth[v, u].reshape(-1), conf[v, u].reshape(-1)
    thr = np.quantile(conf[np.isfinite(depth) & (depth > 0)], conf_q)
    ok = np.isfinite(dd) & (dd > 0) & (cc >= thr)
    pix = np.stack([u.reshape(-1), v.reshape(-1), np.ones(u.size)], 1).astype(np.float64)
    Xc = (pix @ np.linalg.inv(K).T) * dd[:, None]
    Xw = (win["c2w"][k] @ np.c_[Xc, np.ones(len(Xc))].T).T[:, :3]
    Xm = win["s"] * Xw @ win["R"].T + win["t"]
    cen = win["s"] * win["R"] @ win["c2w"][k][:3, 3] + win["t"]
    return Xm, np.linalg.norm(Xm - cen, axis=1), ok


if 4 in parts:
    pairs = []
    keys = sorted(shared)
    for a, b in zip(keys[:-1], keys[1:]):
        if a[0] != b[0]:
            continue
        A, B = shared[a], shared[b]
        common = sorted(set(A["idx"]) & set(B["idx"]))
        lr, rd, frs = [], [], []
        for f in common:
            ka, kb = A["idx"].index(f), B["idx"].index(f)
            XA, rA, okA = unproject_map(A, ka)
            XB, rB, okB = unproject_map(B, kb)
            ok = okA & okB
            if ok.sum() < 50:
                continue
            lr.append(float(np.median(np.log(rA[ok] / rB[ok]))))
            rd.append(float(np.median(np.linalg.norm(XA[ok] - XB[ok], axis=1) / rB[ok])))
            frs.append(f)
        if lr:
            pairs.append({"recording": a[0][-4:], "windows": f"{a[1]}-{b[1]}", "shared_frames_used": len(lr), "scale_ratio_A_over_B_median": round(float(np.exp(np.median(lr))), 3),
                          "scale_ratio_range_over_frames": [round(float(np.exp(min(lr))), 3), round(float(np.exp(max(lr))), 3)], "placement_diff_rel_to_range_median": round(float(np.median(rd)), 3),
                          "s_A_of_the_two": [round(float(A["s"]), 3), round(float(B["s"]), 3)]})
    sr = np.array([abs(np.log(p["scale_ratio_A_over_B_median"])) for p in pairs])
    pd_ = np.array([p["placement_diff_rel_to_range_median"] for p in pairs])
    res["part4_neighbour_consistency"] = {"pairs": pairs, "pairs_count": len(pairs), "scale_mismatch_abs_pct_quantiles_50_90_max": [round(float(100 * (np.exp(v) - 1)), 1) for v in np.percentile(sr, [50, 90, 100])],
                                          "placement_diff_pct_of_range_quantiles_50_90_max": [round(float(100 * v), 1) for v in np.percentile(pd_, [50, 90, 100])]}
    print(json.dumps({k: v for k, v in res["part4_neighbour_consistency"].items() if k != "pairs"}), flush=True)
print(write_report("c07_entry_check", res, cfg, ROOT, ROOT / "reports")[0].name)
