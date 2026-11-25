"""The v1 chain for one recording: per-window Sim(3) from the robot poses (gates from the config), owner rule, filtered map-frame cloud."""

from pathlib import Path

import numpy as np

from d3p.c02_geometry import corrected_T_base_optical
from d3p.c06_pose_scale import fit_sim3
from d3p.c07_placement.placement import frame_owners, window_points


def build_recording_cloud(rec, windows_meta, c05_dir, name, cfg, camera_delta_deg):
    """rec: Recording whose T_map_base are the poses to use (slam_toolbox); windows_meta: the 'windows' list of windows.json; c05_dir/<name>/window_NNN.npz: VGGT-Omega output.
    Returns dict: points (N,3), frame (N,), uv (N,2) pixel in the depth map, window (N,) id of the owning window, windows (rows with validity, s_A, sigma_rel, rotation residual, point counts), owners {frame: window id}."""
    pl, sp = cfg["placement"], cfg["scale_pose"]
    dp, dr = camera_delta_deg
    wins, zs, fits = [], {}, {}
    for w in windows_meta:
        fr = [rec.frames[i] for i in w["frame_indices"]]
        T_bo = [corrected_T_base_optical(f.T_base_optical, dp, dr) for f in fr]
        z = np.load(Path(c05_dir) / name / f"window_{w['window']:03d}.npz")
        robot = np.array([f.T_map_base @ t for f, t in zip(fr, T_bo)])
        fit = fit_sim3(z["c2w"], robot, sp["min_spread_m"], max_sigma_rel=sp["max_sigma_rel"])
        zs[w["window"]], fits[w["window"]] = z, fit
        wins.append({"id": w["window"], "frame_indices": w["frame_indices"], "valid": fit["valid"]})
    owners = frame_owners(wins)
    chunks, rows = [], []
    for w in wins:
        z, fit = zs[w["id"]], fits[w["id"]]
        row = {"window": w["id"], "valid": w["valid"], "spread_m": round(fit["spread_m"], 2), "reason": fit["reason"]}
        if w["valid"]:
            keep = {f for f in w["frame_indices"] if owners.get(f) == w["id"]}
            o = window_points(z["depth"], z["conf"], z["K"], z["c2w"], (fit["s_A"], fit["R"], fit["t"]), w["frame_indices"], keep,
                              pl["conf_quantile"], pl["max_point_range_m"], pl["min_point_range_m"])
            chunks.append(o)
            rr = fit["rot_residual_deg"]
            row.update({"s_A": round(fit["s_A"], 3), "sigma_rel": round(fit["sigma_rel"], 4), "rot_resid_median_deg": round(float(np.median(rr)), 2),
                        "rot_resid_p95_deg": round(float(np.percentile(rr, 95)), 2), "pos_rms_m": round(fit["pos_rms_m"], 3), "frames_owned": len(keep), "points": int(len(o["points"]))})
        else:
            row["s_A_unvalidated"] = None if fit.get("s_A_unvalidated") is None else round(fit["s_A_unvalidated"], 3)
            row["sigma_rel"] = None if fit["sigma_rel"] is None else round(fit["sigma_rel"], 4)
        rows.append(row)
    wid = np.concatenate([np.full(len(c["points"]), w["id"]) for c, w in zip(chunks, [w for w in wins if w["valid"]])])
    return {"points": np.concatenate([c["points"] for c in chunks]), "frame": np.concatenate([c["frame"] for c in chunks]), "uv": np.concatenate([c["uv"] for c in chunks]), "window": wid, "windows": rows, "owners": owners}


def cloud_digest(points, frames):
    """Short hash of a cloud rounded to centimetres (identical clouds give identical digests)."""
    import hashlib
    q = np.round(points * 100).astype(np.int16)
    return hashlib.sha256(q.tobytes() + np.asarray(frames).astype(np.int16).tobytes()).hexdigest()[:16]
