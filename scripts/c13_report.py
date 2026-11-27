"""C13 evaluation on the three recordings: v1 (pose scale A) vs v2 (C11 selector scale) vs v3 (selector scale refined by the pose graph), plus two weight variants and an ablation without the overlap factor.
Same hold-out as C11: keyframes in blocks of 4 by rank, even blocks 'fit', odd blocks 'eval'. Scale B and the selector inputs use the fit frames only; the yardstick (cloud vs LiDAR scan, slab agreement,
beams within 3 m) is evaluated on eval frames only. The graph uses robot poses, the model's own depth (overlap) and the selector's scale; it uses no LiDAR beam of the eval frames.
Seams: neighbouring windows, same frame and pixel, placement difference relative to range (the overlap factor optimises a sparse subset of these pixels, so this number is partly in-sample; the LiDAR hit rate is the independent one).
usage: c13_report.py <c05_dir> <windows_dir> <recordings_dir> <slam_dir>"""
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
from d3p.c07_placement.placement import frame_owners, window_points  # noqa: E402
from d3p.c08_stripe import depth_edge_mask, view_pairs  # noqa: E402
from d3p.c09_stripe_scale import stripe_scale  # noqa: E402
from d3p.c11_selector import replay  # noqa: E402
from d3p.c13_posegraph import GraphWindow, optimize, overlap_points  # noqa: E402
from d3p.common.config import load_config  # noqa: E402
from d3p.common.reporting import write_report  # noqa: E402

cfg = load_config(ROOT / "configs" / "pipeline.yaml")
ev, g, pl, sp, st, sel, pg = cfg["evaluation"], cfg["geometry"], cfg["placement"], cfg["scale_pose"], cfg["stripe"], cfg["selector"], cfg["posegraph"]
c05, wdir, rdir, sdir = (Path(a) for a in sys.argv[1:5])
d = yaml.safe_load(open(ROOT / "datasets" / "robot_20261125_camera.yaml"))["pooled"]
dp, dr = d["camera_delta_pitch_deg"], d["camera_delta_roll_deg"]
LZ = g["lidar_height_m"] - 0.01
RELAXED = {**st, "min_pairs_window": 3, "min_views_window": 1, "max_se_rel": 1e9, "min_inlier_fraction": 0.0, "bootstrap_n": 1}
BLOCK = 4
VARIANTS = ("v1_A", "v2_selector", "v3_graph", "v3_scale_frozen", "v3_scale_frozen_pt0.08")
FROZEN_SIGMA = 0.003                                         # scale prior sigma of the frozen variants: the selector scale stays, only rotation and translation move
P_VARIANT = {"v3_graph": pg, "v3_scale_frozen": pg, "v3_scale_frozen_pt0.08": {**pg, "sigma_pt_rel": 0.08}}


def rnd(x, k=3):
    return None if x is None else round(float(x), k)


def block_bootstrap(vals, blocks, n=1000, seed=0):
    vals, blocks = np.asarray(vals, float), np.asarray(blocks)
    ub = np.unique(blocks)
    s = np.array([vals[blocks == b].sum() for b in ub])
    c = np.array([(blocks == b).sum() for b in ub])
    pick = np.random.default_rng(seed).integers(0, len(ub), (n, len(ub)))
    boots = s[pick].sum(axis=1) / c[pick].sum(axis=1)
    return float(vals.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


res = {"config": {"selector": sel, "posegraph": pg, "stripe": st, "block": BLOCK}, "recordings": {}}

for name in sorted(p.name for p in wdir.iterdir() if p.is_dir()):
    meta = json.load(open(wdir / name / "windows.json"))
    rec = extract_recording(str(rdir / name / "bag"), "/mecanumbot/camera/image/compressed", "/mecanumbot/scan", tf_bag=str(sdir / ("slam_tf_" + name[-4:])), skip_start=1.0, skip_end=1.0)
    wins = meta["windows"]
    order = [w["window"] for w in wins]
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
        info[wid] = {"frames": w["frame_indices"], "z": z, "pose": pose, "pm": z["c2w"][:, :3, 3].mean(axis=0), "robot": robot, "thr_place": float(np.quantile(conf[ok], pl["conf_quantile"])),
                     "s_A": gate["s_A"] if gate["valid"] else None, "sigma_A": gate["sigma_rel"] if gate["valid"] else None, "B_valid": full["valid"], "se_B": full["se_rel"],
                     "s_B_half": half["s_B_unvalidated"] if full["valid"] else None}
    seq = [{"s_A": info[i]["s_A"], "sigma_A": info[i]["sigma_A"], "s_B": info[i]["s_B_half"], "sigma_B": info[i]["se_B"]} for i in order]
    sel_out, sel_sum = replay(seq, sel)
    sel_scale = {i: r["scale"] for i, r in zip(order, sel_out)}
    sel_sigma = {i: r["sigma_rel"] for i, r in zip(order, sel_out)}

    def sim3_with_scale(i, s_new):
        p_ = info[i]["pose"]
        return s_new, p_["R"], p_["t"] + (p_["s_A"] - s_new) * (p_["R"] @ info[i]["pm"])

    # --- graph inputs: init = selector scale on the pose rotation/translation
    init = {i: sim3_with_scale(i, sel_scale[i] if sel_scale[i] is not None else info[i]["pose"]["s_A"]) for i in order}
    overlaps = []
    for a, b in zip(order[:-1], order[1:]):
        shared = sorted(set(info[a]["frames"]) & set(info[b]["frames"]))
        XA, XB, RA, RB = [], [], [], []
        for f in shared:
            ka, kb = info[a]["frames"].index(f), info[b]["frames"].index(f)
            za, zb = info[a]["z"], info[b]["z"]
            Xa, Xb, ra, rb = overlap_points(za["depth"][ka].astype(np.float32), za["conf"][ka].astype(np.float32), za["K"][ka], za["c2w"][ka], info[a]["thr_place"],
                                            zb["depth"][kb].astype(np.float32), zb["conf"][kb].astype(np.float32), zb["K"][kb], zb["c2w"][kb], info[b]["thr_place"], init[a][0], init[b][0], pg["overlap_step_px"],
                                            pl["min_point_range_m"], pl["max_point_range_m"])
            XA.append(Xa), XB.append(Xb), RA.append(ra), RB.append(rb)
        if not XA:
            continue
        XA, XB, RA, RB = (np.concatenate(v) for v in (XA, XB, RA, RB))
        if len(XA) > pg["overlap_max_points"]:
            pick = np.random.default_rng(a).choice(len(XA), pg["overlap_max_points"], replace=False)
            XA, XB, RA, RB = XA[pick], XB[pick], RA[pick], RB[pick]
        overlaps.append({"a": a, "b": b, "X_a": XA, "X_b": XB, "r_a": RA, "r_b": RB})
    graphs = {}
    for var, pp in P_VARIANT.items():
        gw = [GraphWindow(i, info[i]["z"]["c2w"].astype(float), info[i]["robot"], init[i], None if sel_scale[i] is None else (sel_scale[i], FROZEN_SIGMA if "frozen" in var else float(np.hypot(sel_sigma[i], pp["scale_prior_floor_rel"])))) for i in order]
        graphs[var] = optimize(gw, overlaps, pp)
        print(name[-4:], var, "cost", round(graphs[var]["cost_before"], 1), "->", round(graphs[var]["cost_after"], 1), "nfev", graphs[var]["nfev"], "status", graphs[var]["status"], flush=True)

    sims = {"v1_A": {i: (info[i]["pose"]["s_A"], info[i]["pose"]["R"], info[i]["pose"]["t"]) if info[i]["s_A"] is not None else None for i in order},
            "v2_selector": {i: init[i] if sel_scale[i] is not None else None for i in order}}
    for var in P_VARIANT:
        sims[var] = {i: graphs[var]["sim3"][i] if sel_scale[i] is not None else None for i in order}

    def cloud(var):
        vw = [{"id": i, "frame_indices": info[i]["frames"], "valid": sims[var][i] is not None} for i in order]
        owners = frame_owners(vw)
        ch = []
        for w in vw:
            if w["valid"]:
                i = w["id"]
                keep = {f for f in w["frame_indices"] if owners.get(f) == i}
                z = info[i]["z"]
                ch.append(window_points(z["depth"], z["conf"], z["K"], z["c2w"], sims[var][i], w["frame_indices"], keep, pl["conf_quantile"], pl["max_point_range_m"], pl["min_point_range_m"]))
        return np.concatenate([c["points"] for c in ch]), owners

    per_frame = {}
    for var in VARIANTS:
        P, owners = cloud(var)
        Ps = P[np.abs(P[:, 2] - LZ) <= ev["slab_half_m"] + 0.02]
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
        print(name[-4:], var, "windows", sum(v is not None for v in sims[var].values()), "owned", len(owners), "eval frames", len(rows), flush=True)

    blk = {f: rank[f] // 8 for f in rank}
    base = set(per_frame["v1_A"])
    h = lambda r, f: float((np.abs(r[f][1] - 1) <= 0.10).mean()) if len(r[f][1]) else np.nan  # noqa: E731
    entry = {"variants": {}, "selector_summary": sel_sum, "windows": []}
    for var in VARIANTS:
        rows = per_frame[var]
        common = sorted(base & set(rows))
        rr = np.concatenate([rows[f][0] for f in common])
        ra = np.concatenate([rows[f][1] for f in common])
        err = np.abs(ra - 1)
        ent = {"frames_common_with_v1": len(common), "extra_frames": len(set(rows) - base), "hit_5": rnd((err <= 0.05).mean()), "hit_10": rnd((err <= 0.10).mean()), "hit_20": rnd((err <= 0.20).mean()),
               "median_ratio": rnd(np.median(ra)), "abs_err_cm_50_75_90": [rnd(100 * v, 1) for v in np.percentile(err * rr, [50, 75, 90])]}
        for ref in ("v1_A", "v2_selector"):
            if ref == var:
                continue
            pr = [(f, h(rows, f) - h(per_frame[ref], f)) for f in common if f in per_frame[ref]]
            pr = [(f, x) for f, x in pr if np.isfinite(x)]
            if pr:
                m_, lo_, hi_ = block_bootstrap([x for _, x in pr], [blk[f] for f, _ in pr], ev["bootstrap_n"])
                ent[f"hit_10_diff_vs_{ref}"] = [rnd(m_, 4), rnd(lo_, 4), rnd(hi_, 4)]
        seams = []
        for a, b in zip(order[:-1], order[1:]):
            if sims[var][a] is None or sims[var][b] is None:
                continue
            shared = set(info[a]["frames"]) & set(info[b]["frames"])
            o = [window_points(info[i]["z"]["depth"], info[i]["z"]["conf"], info[i]["z"]["K"], info[i]["z"]["c2w"], sims[var][i], info[i]["frames"], shared, pl["conf_quantile"], pl["max_point_range_m"], pl["min_point_range_m"]) for i in (a, b)]
            key = [x["frame"].astype(np.int64) * 400000 + x["uv"][:, 1].astype(np.int64) * 1000 + x["uv"][:, 0] for x in o]
            _, ia, ib = np.intersect1d(key[0], key[1], return_indices=True)
            if len(ia) < 50:
                continue
            dist = np.linalg.norm(o[0]["points"][ia] - o[1]["points"][ib], axis=1)
            seams.append({"pair": (a, b), "rel": float(np.median(dist / (0.5 * (o[0]["range_m"][ia] + o[1]["range_m"][ib])))), "cm": float(100 * np.median(dist))})
        ent["seams"] = {"pairs": len(seams), "median_rel": rnd(np.median([s["rel"] for s in seams]), 4) if seams else None, "median_cm": rnd(np.median([s["cm"] for s in seams]), 1) if seams else None}
        entry["variants"][var] = ent
        print(name[-4:], var, json.dumps({k: ent[k] for k in ent if k != "frames_common_with_v1"}), flush=True)
    entry["windows"] = [{"window": r["window"], **{k: rnd(v, 2) for k, v in r.items() if k != "window"}, "scale_selector": rnd(sel_scale[r["window"]]), "scale_graph": rnd(graphs["v3_graph"]["sim3"][r["window"]][0])} for r in graphs["v3_graph"]["per_window"]]
    res["recordings"][name] = entry

print(write_report("c13_posegraph", res, cfg, ROOT, ROOT / "reports")[0].name)
