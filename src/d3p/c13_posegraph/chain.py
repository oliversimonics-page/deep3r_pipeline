"""The latest chain (v5) for one recording: per window the pose Sim(3) fit and the stripe scale from ALL views, the C11 selector, the 2D map from the scans of ALL keyframes, the slice points,
the overlap points, and the pose graph (robot poses + overlap + scale prior + slice-to-map); then the owner rule and the filtered map-frame cloud. Returns the same dict as
d3p.c07_placement.chain.build_recording_cloud (points, frame, uv, window, windows, owners) so that viewers and metrics can take either chain.
Production mode: no hold-out (the evaluation scripts split the frames; here every frame is used)."""

from pathlib import Path

import numpy as np

from d3p.c02_geometry import corrected_T_base_optical
from d3p.c06_pose_scale import fit_sim3
from d3p.c07_placement.placement import frame_owners, window_points
from d3p.c08_stripe import depth_edge_mask, view_pairs
from d3p.c09_stripe_scale import stripe_scale
from d3p.c11_selector import replay
from d3p.c12_slice_register import DistanceField
from d3p.c13_posegraph.graph import GraphWindow, optimize, overlap_points


def build_v5_cloud(rec, windows_meta, c05_dir, name, cfg, camera_delta_deg, use_overlap=True):
    pl, sp, st, sel, pg, sr, ev, g = cfg["placement"], cfg["scale_pose"], cfg["stripe"], cfg["selector"], cfg["posegraph"], cfg["slice_register"], cfg["evaluation"], cfg["geometry"]
    dp, dr = camera_delta_deg
    lz = g["lidar_height_m"] - 0.01
    order = [w["window"] for w in windows_meta]
    # --- 2D map: endpoints of the scans of every keyframe of the recording
    keyframes = sorted({f for w in windows_meta for f in w["frame_indices"]})
    pts = []
    for f in keyframes:
        fr = rec.frames[f]
        r = np.asarray(fr.scan.ranges, float)
        a = fr.scan.angle_min + np.arange(len(r)) * fr.scan.angle_increment
        ok = np.isfinite(r) & (r >= ev["min_range_m"]) & (r <= sr["map_max_range_m"])
        P = np.c_[r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok]), np.zeros(ok.sum()), np.ones(ok.sum())]
        pts.append((fr.T_map_base @ P.T).T[:, :2])
    field = DistanceField(np.concatenate(pts), sr["field_res_m"], sr["field_max_dist_m"])
    # --- per window: pose fit, stripe scale (all views)
    info = {}
    for w in windows_meta:
        wid = w["window"]
        z = np.load(Path(c05_dir) / name / f"window_{wid:03d}.npz")
        fr = [rec.frames[i] for i in w["frame_indices"]]
        T_bo = [corrected_T_base_optical(f.T_base_optical, dp, dr) for f in fr]
        robot = np.array([f.T_map_base @ t for f, t in zip(fr, T_bo)])
        gate = fit_sim3(z["c2w"], robot, sp["min_spread_m"], max_sigma_rel=sp["max_sigma_rel"])
        pose = fit_sim3(z["c2w"], robot, 0.0)
        dep, conf, K = z["depth"].astype(np.float32), z["conf"].astype(np.float32), z["K"]
        ok = np.isfinite(dep) & (dep > 0)
        thr = float(np.quantile(conf[ok], st["conf_quantile"]))
        views = [view_pairs(f.scan.ranges, f.scan.angle_min, f.scan.angle_increment, T_bo[k], dep[k], conf[k], K[k], lz, st, thr, depth_edge_mask(dep[k], st["edge_rel_grad"], st["edge_dilate_px"])) for k, f in enumerate(fr)]
        full = stripe_scale(views, st)
        info[wid] = {"frames": w["frame_indices"], "z": z, "pose": pose, "pm": z["c2w"][:, :3, 3].mean(axis=0), "robot": robot, "thr_place": float(np.quantile(conf[ok], pl["conf_quantile"])),
                     "s_A": gate["s_A"] if gate["valid"] else None, "sigma_A": gate["sigma_rel"] if gate["valid"] else None, "s_B": full["s_B"], "se_B": full["se_rel"]}
    seq = [{"s_A": info[i]["s_A"], "sigma_A": info[i]["sigma_A"], "s_B": info[i]["s_B"], "sigma_B": info[i]["se_B"]} for i in order]
    sel_out, _ = replay(seq, sel)
    sel_scale = {i: r["scale"] for i, r in zip(order, sel_out)}
    sel_sigma = {i: r["sigma_rel"] for i, r in zip(order, sel_out)}
    placed = [i for i in order if sel_scale[i] is not None]

    def init_sim3(i):
        p_ = info[i]["pose"]
        s_new = sel_scale[i]
        return s_new, p_["R"], p_["t"] + (p_["s_A"] - s_new) * (p_["R"] @ info[i]["pm"])

    init = {i: init_sim3(i) for i in placed}
    owners0 = frame_owners([{"id": i, "frame_indices": info[i]["frames"], "valid": i in init} for i in order])
    slice_model = {}
    for i in placed:
        keep = {f for f in info[i]["frames"] if owners0.get(f) == i}
        z = info[i]["z"]
        o = window_points(z["depth"], z["conf"], z["K"], z["c2w"], init[i], info[i]["frames"], keep, pl["conf_quantile"], pl["max_point_range_m"], pl["min_point_range_m"])
        sl = o["points"][np.abs(o["points"][:, 2] - lz) <= sr["slab_half_m"]]
        s_, R_, t_ = init[i]
        Xm = (sl - t_) @ R_ / s_
        if len(Xm) > pg["slice_max_points"]:
            Xm = Xm[np.random.default_rng(i).choice(len(Xm), pg["slice_max_points"], replace=False)]
        slice_model[i] = Xm
    overlaps = []
    if use_overlap:
        for a, b in zip(placed[:-1], placed[1:]):
            XA, XB, RA, RB = [], [], [], []
            for f in sorted(set(info[a]["frames"]) & set(info[b]["frames"])):
                ka, kb = info[a]["frames"].index(f), info[b]["frames"].index(f)
                za, zb = info[a]["z"], info[b]["z"]
                Xa, Xb, ra, rb = overlap_points(za["depth"][ka].astype(np.float32), za["conf"][ka].astype(np.float32), za["K"][ka], za["c2w"][ka], info[a]["thr_place"],
                                                zb["depth"][kb].astype(np.float32), zb["conf"][kb].astype(np.float32), zb["K"][kb], zb["c2w"][kb], info[b]["thr_place"], init[a][0], init[b][0],
                                                pg["overlap_step_px"], pl["min_point_range_m"], pl["max_point_range_m"])
                XA.append(Xa), XB.append(Xb), RA.append(ra), RB.append(rb)
            if not XA:
                continue
            XA, XB, RA, RB = (np.concatenate(v) for v in (XA, XB, RA, RB))
            if len(XA) > pg["overlap_max_points"]:
                pick = np.random.default_rng(a).choice(len(XA), pg["overlap_max_points"], replace=False)
                XA, XB, RA, RB = XA[pick], XB[pick], RA[pick], RB[pick]
            overlaps.append({"a": a, "b": b, "X_a": XA, "X_b": XB, "r_a": RA, "r_b": RB})
    gw = [GraphWindow(i, info[i]["z"]["c2w"].astype(float), info[i]["robot"], init[i], (sel_scale[i], float(np.hypot(sel_sigma[i], pg["scale_prior_floor_rel"]))), slice_model.get(i)) for i in placed]
    graph = optimize(gw, overlaps, pg, field)
    sims = graph["sim3"]
    # --- owner rule and cloud
    wins = [{"id": i, "frame_indices": info[i]["frames"], "valid": i in sims} for i in order]
    owners = frame_owners(wins)
    chunks, rows = [], []
    change = {r["window"]: r for r in graph["per_window"]}
    for w in wins:
        i = w["id"]
        row = {"window": i, "valid": w["valid"], "s_A": None if info[i]["s_A"] is None else round(info[i]["s_A"], 3), "s_B": None if info[i]["s_B"] is None else round(info[i]["s_B"], 3)}
        if w["valid"]:
            keep = {f for f in w["frame_indices"] if owners.get(f) == i}
            z = info[i]["z"]
            o = window_points(z["depth"], z["conf"], z["K"], z["c2w"], sims[i], w["frame_indices"], keep, pl["conf_quantile"], pl["max_point_range_m"], pl["min_point_range_m"])
            chunks.append((o, i))
            row.update({"scale_selector": round(sel_scale[i], 3), "scale_graph": round(float(sims[i][0]), 3), "graph_rotation_deg": round(change[i]["rotation_deg"], 2), "graph_shift_cm": round(change[i]["centre_shift_cm"], 1), "points": int(len(o["points"]))})
        rows.append(row)
    return {"points": np.concatenate([o["points"] for o, _ in chunks]), "frame": np.concatenate([o["frame"] for o, _ in chunks]), "uv": np.concatenate([o["uv"] for o, _ in chunks]),
            "window": np.concatenate([np.full(len(o["points"]), i) for o, i in chunks]), "windows": rows, "owners": owners, "graph": {k: graph[k] for k in ("cost_before", "cost_after", "nfev", "status")}}
