"""C11 evidence and the v2 evaluation. (1) Replay of the selector on the 32 windows with the full-window scales (disagreement histogram, case frequencies, switches, held runs).
(2) Held-out cloud-level C3 yardstick of four scale variants per recording: A (v1 baseline), B only, selector (disagree -> A), selector (disagree -> B).
Hold-out: the keyframes of a recording are cut into blocks of 4 (by their rank); even blocks are 'fit' frames, odd blocks 'eval' frames. Scale B (and the A-B selector inputs) are estimated from
the fit frames of a window ONLY; the yardstick compares the fused cloud with the LiDAR scans of eval frames ONLY, so no scan that decided a scale is used to judge it. Scale A uses poses only.
Validity of B is taken from the full-window estimate (the gates need the full pair count), its value from the fit frames. Windows that have no pose scale get R and t from a gate-free pose fit.
Also: seam size between neighbouring windows (placement difference of the same pixels, relative to range) per variant.
usage: c11_report.py <c05_dir> <windows_dir> <recordings_dir> <slam_dir>"""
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
from d3p.c07_placement.chain import cloud_digest  # noqa: E402
from d3p.c07_placement.placement import frame_owners, window_points  # noqa: E402
from d3p.c08_stripe import depth_edge_mask, view_pairs  # noqa: E402
from d3p.c09_stripe_scale import stripe_scale  # noqa: E402
from d3p.c11_selector import replay  # noqa: E402
from d3p.common.config import load_config  # noqa: E402
from d3p.common.reporting import write_report  # noqa: E402

cfg = load_config(ROOT / "configs" / "pipeline.yaml")
ev, g, pl, sp, st, sel = cfg["evaluation"], cfg["geometry"], cfg["placement"], cfg["scale_pose"], cfg["stripe"], cfg["selector"]
c05, wdir, rdir, sdir = (Path(a) for a in sys.argv[1:5])
d = yaml.safe_load(open(ROOT / "datasets" / "robot_20261125_camera.yaml"))["pooled"]
dp, dr = d["camera_delta_pitch_deg"], d["camera_delta_roll_deg"]
gold = json.load(open(ROOT / "datasets" / "golden_v1_2026-11-25.json"))["recordings"]
LZ = g["lidar_height_m"] - 0.01
RELAXED = {**st, "min_pairs_window": 3, "min_views_window": 1, "max_se_rel": 1e9, "min_inlier_fraction": 0.0, "bootstrap_n": 1}
BLOCK = 4
VARIANTS = ("A", "B", "selector_A", "selector_B")
SEL_B = {**sel, "disagree_choice": "B"}


def rnd(x, k=3):
    return None if x is None else round(float(x), k)


def block_bootstrap(vals, blocks, n=1000, seed=0):
    """Mean of vals with a 95 % interval from resampling whole blocks (neighbouring frames are not independent)."""
    vals, blocks = np.asarray(vals, float), np.asarray(blocks)
    ub = np.unique(blocks)
    s = np.array([vals[blocks == b].sum() for b in ub])
    c = np.array([(blocks == b).sum() for b in ub])
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(ub), (n, len(ub)))
    boots = s[pick].sum(axis=1) / c[pick].sum(axis=1)
    return float(vals.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


res = {"config": {"selector": sel, "stripe": st, "block": BLOCK}, "recordings": {}}
all_full = []

for name in sorted(p.name for p in wdir.iterdir() if p.is_dir()):
    meta = json.load(open(wdir / name / "windows.json"))
    rec = extract_recording(str(rdir / name / "bag"), "/mecanumbot/camera/image/compressed", "/mecanumbot/scan", tf_bag=str(sdir / ("slam_tf_" + name[-4:])), skip_start=1.0, skip_end=1.0)
    wins = meta["windows"]
    rank = {f: i for i, f in enumerate(sorted({f for w in wins for f in w["frame_indices"]}))}
    is_fit = lambda f: (rank[f] // BLOCK) % 2 == 0  # noqa: E731
    info = {}
    for w in wins:
        wid = w["window"]
        z = np.load(c05 / name / f"window_{wid:03d}.npz")
        fr = [rec.frames[i] for i in w["frame_indices"]]
        T_bo = [corrected_T_base_optical(f.T_base_optical, dp, dr) for f in fr]
        robot = np.array([f.T_map_base @ t for f, t in zip(fr, T_bo)])
        gate = fit_sim3(z["c2w"], robot, sp["min_spread_m"], max_sigma_rel=sp["max_sigma_rel"])
        pose = fit_sim3(z["c2w"], robot, 0.0)
        dep, conf, K = z["depth"].astype(np.float32), z["conf"].astype(np.float32), z["K"]
        ok = np.isfinite(dep) & (dep > 0)
        thr = float(np.quantile(conf[ok], st["conf_quantile"]))
        views = [view_pairs(f.scan.ranges, f.scan.angle_min, f.scan.angle_increment, T_bo[k], dep[k], conf[k], K[k], LZ, st, thr, depth_edge_mask(dep[k], st["edge_rel_grad"], st["edge_dilate_px"])) for k, f in enumerate(fr)]
        full = stripe_scale(views, st)
        half = stripe_scale([v for v, f in zip(views, w["frame_indices"]) if is_fit(f)], RELAXED)
        info[wid] = {"frames": w["frame_indices"], "z": z, "pose": pose, "pm": z["c2w"][:, :3, 3].mean(axis=0),
                     "s_A": gate["s_A"] if gate["valid"] else None, "sigma_A": gate["sigma_rel"] if gate["valid"] else None,
                     "B_valid": full["valid"], "s_B_full": full["s_B"], "se_B": full["se_rel"], "s_B_half": half["s_B_unvalidated"], "n_fit_views": int(sum(is_fit(f) for f in w["frame_indices"]))}
    order = [w["window"] for w in wins]
    # (1) selector replay with the production inputs (all views)
    seq_full = [{"s_A": info[i]["s_A"], "sigma_A": info[i]["sigma_A"], "s_B": info[i]["s_B_full"], "sigma_B": info[i]["se_B"]} for i in order]
    out_full, summ = replay(seq_full, sel)
    all_full.append((name, seq_full, out_full, summ))
    # (2) scale variants from the hold-out values
    seq_half = [{"s_A": info[i]["s_A"], "sigma_A": info[i]["sigma_A"], "s_B": info[i]["s_B_half"] if info[i]["B_valid"] else None, "sigma_B": info[i]["se_B"]} for i in order]
    scales = {"A": {i: s["s_A"] for i, s in zip(order, seq_half)}, "B": {i: s["s_B"] for i, s in zip(order, seq_half)},
              "selector_A": {i: r["scale"] for i, r in zip(order, replay(seq_half, sel)[0])}, "selector_B": {i: r["scale"] for i, r in zip(order, replay(seq_half, SEL_B)[0])}}

    def sim3_for(i, s_new):
        p_ = info[i]["pose"]
        return s_new, p_["R"], p_["t"] + (p_["s_A"] - s_new) * (p_["R"] @ info[i]["pm"])

    def cloud(var, keep_override=None):
        vw = [{"id": i, "frame_indices": info[i]["frames"], "valid": scales[var][i] is not None} for i in order]
        owners = frame_owners(vw)
        ch = []
        for w in vw:
            if not w["valid"]:
                continue
            i = w["id"]
            keep = {f for f in w["frame_indices"] if owners.get(f) == i}
            z = info[i]["z"]
            ch.append(window_points(z["depth"], z["conf"], z["K"], z["c2w"], sim3_for(i, scales[var][i]), w["frame_indices"], keep, pl["conf_quantile"], pl["max_point_range_m"], pl["min_point_range_m"]))
        return (np.concatenate([c["points"] for c in ch]), np.concatenate([c["frame"] for c in ch]), owners) if ch else (np.zeros((0, 3)), np.zeros(0, int), owners)

    per_frame = {}
    clouds = {}
    for var in VARIANTS:
        P, F, owners = cloud(var)
        clouds[var] = (P, F, owners)
        slab = np.abs(P[:, 2] - LZ) <= ev["slab_half_m"] + 0.02
        Ps = P[slab]
        rows = {}
        for f in sorted(x for x in owners if not is_fit(x)):
            fr_ = rec.frames[f]
            inv = np.linalg.inv(fr_.T_map_base)
            pb = Ps @ inv[:3, :3].T + inv[:3, 3]
            m = slab_agreement(np.c_[pb[:, :2], pb[:, 2] - LZ], fr_.scan.ranges, fr_.scan.angle_min, fr_.scan.angle_increment, ev["slab_half_m"], ev["min_range_m"], ev["tolerance"])
            rng_b = np.asarray(fr_.scan.ranges)[m["beam_index"]]
            c = np.isfinite(m["ratios"]) & (rng_b <= 3.0)
            rows[f] = (rng_b[c], m["ratios"][c], int((rng_b <= 3.0).sum()))
        per_frame[var] = rows
        print(name[-4:], var, "windows", sum(v is not None for v in scales[var].values()), "owned frames", len(owners), "eval frames", len(rows), flush=True)

    base_set = set(per_frame["A"])
    entry = {"windows": [{"window": i, "s_A": rnd(info[i]["s_A"]), "B_valid": info[i]["B_valid"], "s_B_full": rnd(info[i]["s_B_full"]), "s_B_fit_frames": rnd(info[i]["s_B_half"]),
                          **{f"scale_{v}": rnd(scales[v][i]) for v in VARIANTS}} for i in order],
             "golden_check_A_cloud_sha": cloud_digest(clouds["A"][0], clouds["A"][1]), "golden_sha": gold[name]["cloud_sha"],
             "variants": {}}
    blk = {f: rank[f] // 8 for f in rank}
    for var in VARIANTS:
        rows = per_frame[var]
        common = sorted(base_set & set(rows))
        extra = sorted(set(rows) - base_set)

        def stats(frames, rows=rows):
            if not frames:
                return None
            rr = np.concatenate([rows[f][0] for f in frames])
            ra = np.concatenate([rows[f][1] for f in frames])
            err = np.abs(ra - 1)
            tot = sum(rows[f][2] for f in frames)
            return {"frames": len(frames), "coverage_within_3m": rnd(len(ra) / max(tot, 1)), "hit_5": rnd((err <= 0.05).mean()), "hit_10": rnd((err <= 0.10).mean()), "hit_20": rnd((err <= 0.20).mean()),
                    "median_ratio": rnd(np.median(ra)), "abs_err_cm_50_75_90": [rnd(100 * v, 1) for v in np.percentile(err * rr, [50, 75, 90])]}
        ent = {"on_baseline_frames": stats(common), "extra_frames_only_this_variant_covers": stats(extra)}
        h = lambda f, rows=rows: float((np.abs(rows[f][1] - 1) <= 0.10).mean()) if len(rows[f][1]) else np.nan  # noqa: E731
        hb = lambda f: float((np.abs(per_frame["A"][f][1] - 1) <= 0.10).mean()) if len(per_frame["A"][f][1]) else np.nan  # noqa: E731
        paired = [(f, h(f) - hb(f)) for f in common]
        paired = [(f, x) for f, x in paired if np.isfinite(x)]
        if var != "A" and paired:
            m_, lo_, hi_ = block_bootstrap([x for _, x in paired], [blk[f] for f, _ in paired], ev["bootstrap_n"])
            ent["hit_10_per_frame_diff_vs_A"] = [rnd(m_, 4), rnd(lo_, 4), rnd(hi_, 4)]
        mine = [h(f) for f in common if np.isfinite(h(f))]
        if mine:
            m_, lo_, hi_ = block_bootstrap(mine, [blk[f] for f in common if np.isfinite(h(f))], ev["bootstrap_n"])
            ent["hit_10_per_frame_mean_ci95"] = [rnd(m_), rnd(lo_), rnd(hi_)]
        entry["variants"][var] = ent
    # seams: neighbouring windows on their shared frames
    seams = {}
    for var in VARIANTS:
        vals = []
        for a, b in zip(order[:-1], order[1:]):
            if scales[var][a] is None or scales[var][b] is None:
                continue
            shared = set(info[a]["frames"]) & set(info[b]["frames"])
            if not shared:
                continue
            o = [window_points(info[i]["z"]["depth"], info[i]["z"]["conf"], info[i]["z"]["K"], info[i]["z"]["c2w"], sim3_for(i, scales[var][i]), info[i]["frames"], shared, pl["conf_quantile"], pl["max_point_range_m"], pl["min_point_range_m"]) for i in (a, b)]
            key = [x["frame"].astype(np.int64) * 400000 + x["uv"][:, 1].astype(np.int64) * 1000 + x["uv"][:, 0] for x in o]
            _, ia, ib = np.intersect1d(key[0], key[1], return_indices=True)
            if len(ia) < 50:
                continue
            dist = np.linalg.norm(o[0]["points"][ia] - o[1]["points"][ib], axis=1)
            rng_m = 0.5 * (o[0]["range_m"][ia] + o[1]["range_m"][ib])
            vals.append({"pair": (a, b), "median_rel": float(np.median(dist / rng_m)), "median_cm": float(100 * np.median(dist))})
        seams[var] = vals
    common_pairs = {v["pair"] for v in seams["A"]}
    entry["seams"] = {var: {"pairs": len(vs), "median_rel_all_pairs": rnd(np.median([v["median_rel"] for v in vs]), 4) if vs else None,
                            "median_rel_on_A_pairs": rnd(np.median([v["median_rel"] for v in vs if v["pair"] in common_pairs]), 4) if any(v["pair"] in common_pairs for v in vs) else None,
                            "median_cm_on_A_pairs": rnd(np.median([v["median_cm"] for v in vs if v["pair"] in common_pairs]), 1) if any(v["pair"] in common_pairs for v in vs) else None} for var, vs in seams.items()}
    entry["replay_full"] = {"summary": summ, "rows": [{"window": i, "state": r["state"], "source": r["source"], "scale": rnd(r["scale"]), "sigma_rel": rnd(r["sigma_rel"], 4), "disagreement": rnd(r["disagreement"], 4)} for i, r in zip(order, out_full)]}
    res["recordings"][name] = entry
    print(name[-4:], "sha check", entry["golden_check_A_cloud_sha"], entry["golden_sha"], flush=True)
    for var in VARIANTS:
        print("  ", var, json.dumps(entry["variants"][var]), "| seams", entry["seams"][var], flush=True)

dis = np.array([abs(r["disagreement"]) for _, _, out, _ in all_full for r in out if r["disagreement"] is not None])
edges = [0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 1.0]
tot_counts = {k: sum(s["counts"][k] for *_, s in all_full) for k in all_full[0][3]["counts"]}
res["replay_all"] = {"windows_with_both_scales": int(len(dis)), "disagreement_hist_bins": edges, "disagreement_hist": np.histogram(dis, edges)[0].tolist(), "disagreement_quantiles_50_90_max": [rnd(v, 4) for v in np.percentile(dis, [50, 90, 100])],
                     "state_counts": tot_counts, "switches": [s["switches"] for *_, s in all_full], "held_runs": [s["held_run_lengths"] for *_, s in all_full]}
print(json.dumps(res["replay_all"]), flush=True)
print(write_report("c11_selector", res, cfg, ROOT, ROOT / "reports")[0].name)
