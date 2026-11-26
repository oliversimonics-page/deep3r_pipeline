"""C10 evaluation: baselines 4 (Depth Anything, per-image affine fit to the stripe) and 5 (MapAnything with five input sets) against the v1 pose-scale baseline A, with the C3 yardstick.
Fairness rules, the same for every variant:
  * same frames: the keyframes owned by valid windows of the v1 chain (so coverage is identical); all clouds are built from those frames only, points within 3 m of their camera;
  * stripe hold-out: scan beams are split by bearing into 10-degree sectors; EVEN sectors are the 'input' (they feed the Depth Anything fit and the MapAnything sparse depth), only ODD sectors
    are scored, so no beam that decided a scale or a depth is used to judge it. (The pose-scale baseline uses no beam at all and is scored on the same odd sectors.)
  * the yardstick is the slab agreement of the fused cloud with the scan (+-3 cm slab, tolerance 0.20 in the config), beams within 3 m.
Placement: A = Sim(3) from poses (golden v1). Depth Anything = metric depth per image placed with the robot pose. MapAnything: every variant is placed by the pose Sim(3) fit (gates as in v1), because the
model returns its output in the frame of the FIRST camera (checked: the frame differs from the map frame by 100-144 degrees), not in the input map frame; the fitted scale of the pose/stripe variants is
reported separately as a metric-consistency number (notes: *_output_vs_robot_poses).
usage: c10_report.py <c05_dir> <windows_dir> <recordings_dir> <slam_dir> <da_dir> <ma_dir>... (ma dirs: one per checkpoint, e.g. data/c10/ma)"""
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
from d3p.c06_pose_scale import fit_sim3  # noqa: E402
from d3p.c07_placement.chain import build_recording_cloud  # noqa: E402
from d3p.c07_placement.placement import window_points  # noqa: E402
from d3p.c08_stripe import depth_edge_mask, view_pairs  # noqa: E402
from d3p.c10_baselines import fit_view, metric_depth, view_points  # noqa: E402
from d3p.common.config import load_config  # noqa: E402
from d3p.common.reporting import write_report  # noqa: E402

cfg = load_config(ROOT / "configs" / "pipeline.yaml")
ev, g, pl, sp, st = cfg["evaluation"], cfg["geometry"], cfg["placement"], cfg["scale_pose"], cfg["stripe"]
c05, wdir, rdir, sdir, dadir = (Path(a) for a in sys.argv[1:6])
madirs = [Path(a) for a in sys.argv[6:]]
d = yaml.safe_load(open(ROOT / "datasets" / "robot_20261125_camera.yaml"))["pooled"]
dp, dr = d["camera_delta_pitch_deg"], d["camera_delta_roll_deg"]
LZ = g["lidar_height_m"] - 0.01
SECTOR_DEG, MAX_RANGE, EVAL_BINS = 10.0, 3.0, [0.25, 1.0, 1.5, 2.0, 3.0]
MA_VARIANTS = ("img", "img_K", "img_K_pose", "img_K_stripe", "img_K_pose_stripe")
POSE_PLACED = ("img", "img_K")
DA_W, DA_H = 640, 360
s_ = DA_W / g["image_width"]
K_DA = np.array([[(g["image_width"] / 2) / np.tan(np.radians(g["hfov_deg"]) / 2) * s_, 0, DA_W / 2], [0, (g["image_height"] / 2) / np.tan(np.radians(g["vfov_deg"]) / 2) * s_, DA_H / 2], [0, 0, 1.0]])


def rnd(x, k=3):
    return None if x is None else round(float(x), k)


def odd_sector(bearing):
    return (np.floor(np.degrees(bearing) / SECTOR_DEG).astype(int) % 2) == 1


def block_bootstrap(vals, blocks, n=1000, seed=0):
    vals, blocks = np.asarray(vals, float), np.asarray(blocks)
    ub = np.unique(blocks)
    s = np.array([vals[blocks == b].sum() for b in ub])
    c = np.array([(blocks == b).sum() for b in ub])
    pick = np.random.default_rng(seed).integers(0, len(ub), (n, len(ub)))
    boots = s[pick].sum(axis=1) / c[pick].sum(axis=1)
    return float(vals.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def score(P, rec, frames):
    """Per evaluated frame: (range, ratio) of the odd-sector beams within 3 m covered by the cloud, and the number of odd-sector beams within 3 m."""
    slab = np.abs(P[:, 2] - LZ) <= ev["slab_half_m"] + 0.02
    Ps = P[slab]
    rows = {}
    for f in frames:
        fr = rec.frames[f]
        inv = np.linalg.inv(fr.T_map_base)
        pb = Ps @ inv[:3, :3].T + inv[:3, 3]
        m = slab_agreement(np.c_[pb[:, :2], pb[:, 2] - LZ], fr.scan.ranges, fr.scan.angle_min, fr.scan.angle_increment, ev["slab_half_m"], ev["min_range_m"], ev["tolerance"])
        r_all = np.asarray(fr.scan.ranges, float)
        ang = fr.scan.angle_min + np.arange(len(r_all)) * fr.scan.angle_increment
        eligible = np.isfinite(r_all) & (r_all >= ev["min_range_m"]) & (r_all <= MAX_RANGE) & odd_sector(ang)
        b = m["beam_index"]
        c = np.isfinite(m["ratios"]) & eligible[b]
        rows[f] = (r_all[b][c], m["ratios"][c], int(eligible.sum()))
    return rows


def summarize(rows, frames, ref_rows=None, blk=None):
    frames = [f for f in frames if f in rows]
    rr = np.concatenate([rows[f][0] for f in frames]) if frames else np.zeros(0)
    ra = np.concatenate([rows[f][1] for f in frames]) if frames else np.zeros(0)
    tot = sum(rows[f][2] for f in frames)
    if len(ra) == 0:
        return {"frames": len(frames), "coverage": 0.0}
    err = np.abs(ra - 1)
    out = {"frames": len(frames), "coverage_of_odd_sector_beams_within_3m": rnd(len(ra) / max(tot, 1)), "hit_5": rnd((err <= 0.05).mean()), "hit_10": rnd((err <= 0.10).mean()), "hit_20": rnd((err <= 0.20).mean()),
           "median_ratio_cloud_over_lidar": rnd(np.median(ra)), "abs_err_cm_50_75_90": [rnd(100 * v, 1) for v in np.percentile(err * rr, [50, 75, 90])],
           "by_range": [{"range_m": f"{lo}-{hi}", "n": int(((rr >= lo) & (rr < hi)).sum()), "median_ratio": rnd(np.median(ra[(rr >= lo) & (rr < hi)])) if ((rr >= lo) & (rr < hi)).sum() > 20 else None,
                         "hit_10": rnd((err[(rr >= lo) & (rr < hi)] <= 0.10).mean()) if ((rr >= lo) & (rr < hi)).sum() > 20 else None} for lo, hi in zip(EVAL_BINS[:-1], EVAL_BINS[1:])]}
    h = lambda r, f: float((np.abs(r[f][1] - 1) <= 0.10).mean()) if len(r[f][1]) else np.nan  # noqa: E731
    mine = [(f, h(rows, f)) for f in frames if np.isfinite(h(rows, f))]
    if mine:
        m_, lo_, hi_ = block_bootstrap([x for _, x in mine], [blk[f] for f, _ in mine], ev["bootstrap_n"])
        out["hit_10_per_frame_mean_ci95"] = [rnd(m_), rnd(lo_), rnd(hi_)]
    if ref_rows is not None:
        pr = [(f, h(rows, f) - h(ref_rows, f)) for f in frames if f in ref_rows and np.isfinite(h(rows, f)) and np.isfinite(h(ref_rows, f))]
        if pr:
            m_, lo_, hi_ = block_bootstrap([x for _, x in pr], [blk[f] for f, _ in pr], ev["bootstrap_n"])
            out["hit_10_per_frame_diff_vs_A"] = [rnd(m_, 4), rnd(lo_, 4), rnd(hi_, 4)]
    return out


res = {"config": {"sector_deg": SECTOR_DEG, "max_range_m": MAX_RANGE, "da_model": "depth-anything/Depth-Anything-V2-Large-hf (CC-BY-NC-4.0)", "ma_dirs": [str(p) for p in madirs]}, "recordings": {}}

for name in sorted(p.name for p in wdir.iterdir() if p.is_dir()):
    meta = json.load(open(wdir / name / "windows.json"))
    rec = extract_recording(str(rdir / name / "bag"), "/mecanumbot/camera/image/compressed", "/mecanumbot/scan", tf_bag=str(sdir / ("slam_tf_" + name[-4:])), skip_start=1.0, skip_end=1.0)
    built = build_recording_cloud(rec, meta["windows"], c05, name, cfg, (dp, dr))
    owners = built["owners"]
    frames = sorted(owners)
    blk = {f: i // 8 for i, f in enumerate(sorted({f for w in meta["windows"] for f in w["frame_indices"]}))}
    clouds = {"A_pose_scale": built["points"]}
    notes = {}
    # --- baseline 4: Depth Anything, per image
    da = np.load(dadir / f"{name}.npz")
    row_of = {int(f): i for i, f in enumerate(da["frame_indices"])}
    pts, valid_views, reasons = [], 0, {}
    for f in frames:
        fr = rec.frames[f]
        T = corrected_T_base_optical(fr.T_base_optical, dp, dr)
        pred = da["pred"][row_of[f]].astype(np.float32)
        pseudo = (1.0 / np.maximum(pred, 1e-3)).astype(np.float32)
        pr = view_pairs(fr.scan.ranges, fr.scan.angle_min, fr.scan.angle_increment, T, pseudo, np.ones_like(pseudo), K_DA, LZ, st, -np.inf, depth_edge_mask(pseudo, st["edge_rel_grad"], st["edge_dilate_px"]))
        bearing = fr.scan.angle_min + pr["beam"] * fr.scan.angle_increment
        inp = ~odd_sector(bearing)
        fit = fit_view(pr["z_lidar"][inp], 1.0 / pr["depth"][inp], mode="disparity", min_pairs=8, min_spread=1.1)
        if not fit["valid"]:
            reasons[fit["reason"].split(" ")[0] + " " + fit["reason"].split(" ")[1] if fit["reason"] else "?"] = reasons.get(fit["reason"].split(" ")[0] + " " + fit["reason"].split(" ")[1], 0) + 1
            continue
        valid_views += 1
        pts.append(view_points(metric_depth(pred, fit), K_DA, fr.T_map_base @ T, 4, MAX_RANGE, pl["min_point_range_m"]))
    clouds["DA_affine_per_image"] = np.concatenate(pts) if pts else np.zeros((0, 3))
    notes["DA_views_valid"] = f"{valid_views}/{len(frames)}"
    notes["DA_invalid_reasons"] = reasons
    print(name[-4:], "DA valid views", notes["DA_views_valid"], reasons, flush=True)
    # --- baseline 5: MapAnything
    for madir in madirs:
        tag = madir.name
        files = sorted((madir / name).glob("window_*.npz"))
        if not files:
            continue
        per_var = {v: [] for v in MA_VARIANTS}
        diag = {v: [] for v in MA_VARIANTS}
        for fpath in files:
            wid = int(fpath.stem.split("_")[1])
            z = np.load(fpath)
            inp = np.load(Path(sys.argv[0]).resolve().parents[1] / "data" / "c10_inputs" / name / fpath.name)
            frames_w = [int(x) for x in z["frame_indices"]]
            keep = {f for f in frames_w if owners.get(f) == wid}
            robot = inp["T_map_cam"]
            for v in MA_VARIANTS:
                c2w, dep, conf, K = z[f"{v}__c2w"].astype(float), z[f"{v}__depth_z"].astype(np.float32), z[f"{v}__conf"].astype(np.float32), z[f"{v}__K"].astype(float)
                fit = fit_sim3(c2w, robot, 0.0)
                if fit["s_A"] is not None:
                    diag[v].append({"window": wid, "scale_to_robot": fit["s_A"], "pose_rms_m": fit["pos_rms_m"], "rot_resid_median_deg": float(np.median(fit["rot_residual_deg"]))})
                gate = fit_sim3(c2w, robot, sp["min_spread_m"], max_sigma_rel=sp["max_sigma_rel"])
                options = [("", (gate["s_A"], gate["R"], gate["t"]))] if gate["valid"] else []
                if not keep:
                    continue
                for suffix, sim in options:
                    o = window_points(dep, conf, K, c2w, sim, frames_w, keep, pl["conf_quantile"], pl["max_point_range_m"], pl["min_point_range_m"])
                    per_var.setdefault(v + suffix, []).append(o["points"])
        for v, chunks in per_var.items():
            clouds[f"MA[{tag}]_{v}"] = np.concatenate(chunks) if chunks else np.zeros((0, 3))
        for v in MA_VARIANTS:
            if diag[v]:
                sc = np.array([x["scale_to_robot"] for x in diag[v]])
                notes[f"MA[{tag}]_{v}_output_vs_robot_poses"] = {"windows": len(sc), "scale_median": rnd(np.median(sc)), "scale_p10_p90": [rnd(np.percentile(sc, 10)), rnd(np.percentile(sc, 90))],
                                                                 "pos_rms_m_median": rnd(np.median([x["pose_rms_m"] for x in diag[v]])), "rot_resid_median_deg": rnd(np.median([x["rot_resid_median_deg"] for x in diag[v]]), 2)}
    # --- scoring
    rows = {k: score(P, rec, frames) for k, P in clouds.items() if len(P)}
    ent = {"notes": notes, "points": {k: int(len(P)) for k, P in clouds.items()}, "variants": {}}
    for k in rows:
        ent["variants"][k] = summarize(rows[k], frames, None if k == "A_pose_scale" else rows["A_pose_scale"], blk)
        print(name[-4:], k, json.dumps({x: ent["variants"][k].get(x) for x in ("coverage_of_odd_sector_beams_within_3m", "hit_5", "hit_10", "hit_20", "median_ratio_cloud_over_lidar", "abs_err_cm_50_75_90", "hit_10_per_frame_diff_vs_A")}), flush=True)
    res["recordings"][name] = ent

print(write_report("c10_baselines", res, cfg, ROOT, ROOT / "reports")[0].name)
