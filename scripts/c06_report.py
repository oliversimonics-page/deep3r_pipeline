"""C6 evidence: pose-based Sim(3) (scale A) of every VGGT-Omega window of the three recordings.
usage: c06_report.py <c05_dir> <windows_dir> <recordings_dir> [--planar]
Robot camera pose of a keyframe = T_map_base @ corrected T_base_optical (camera delta of the standard capture pose, datasets/robot_20261125_camera.yaml)."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from d3p.c01_contract.extract import extract_recording  # noqa: E402
from d3p.c02_geometry import corrected_T_base_optical  # noqa: E402
from d3p.c06_pose_scale import fit_sim3  # noqa: E402
from d3p.common.config import load_config  # noqa: E402
from d3p.common.reporting import write_report  # noqa: E402

cfg = load_config(ROOT / "configs" / "pipeline.yaml")
c05, wdir, rdir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
planar = "--planar" in sys.argv
delta = yaml.safe_load(open(ROOT / "datasets" / "robot_20261125_camera.yaml"))["pooled"]
dp, dr = delta["camera_delta_pitch_deg"], delta["camera_delta_roll_deg"]
res = {"camera_delta_deg": [dp, dr], "planar": planar, "min_spread_m": cfg["windowing"]["min_spread_m"], "recordings": {}}
allrows = []
for name in sorted(p.name for p in wdir.iterdir() if p.is_dir()):
    meta = json.load(open(wdir / name / "windows.json"))
    rec = extract_recording(str(rdir / name / "bag"), "/mecanumbot/camera/image/compressed", "/mecanumbot/scan", skip_start=1.0, skip_end=1.0, identity_map=True)
    rows = []
    for w in meta["windows"]:
        npz = np.load(c05 / name / f"window_{w['window']:03d}.npz")
        robot = np.array([rec.frames[i].T_map_base @ corrected_T_base_optical(rec.frames[i].T_base_optical, dp, dr) for i in w["frame_indices"]])
        out = fit_sim3(npz["c2w"], robot, cfg["scale_pose"]["min_spread_m"], planar=planar)
        row = {"window": w["window"], "valid": out["valid"], "s_A": None if out["s_A"] is None else round(out["s_A"], 4), "spread_m": round(out["spread_m"], 3),
               "reason": out["reason"]}
        if out["valid"]:
            rr = out["rot_residual_deg"]
            row.update({"rot_residual_deg_median": round(float(np.median(rr)), 2), "rot_residual_deg_p95": round(float(np.percentile(rr, 95)), 2),
                        "rot_residual_deg_max": round(float(rr.max()), 2), "pos_rms_m": round(out["pos_rms_m"], 4),
                        "pos_rms_rel_spread": round(out["pos_rms_m"] / out["spread_m"], 3), "path_ratio_robot_over_model": round(out["path_ratio"], 4),
                        "model_path_shorter_by": round(out["path_ratio"], 2)})
        rows.append(row)
    s = np.array([r["s_A"] for r in rows if r["valid"]])
    res["recordings"][name] = {"windows": rows, "valid": int(len(s)), "s_A_median": round(float(np.median(s)), 3), "s_A_min_max": [round(float(s.min()), 3), round(float(s.max()), 3)],
                               "s_A_cv": round(float(s.std() / s.mean()), 3), "sha": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()[:16]}
    allrows += [r for r in rows if r["valid"]]
    print(name, {k: v for k, v in res["recordings"][name].items() if k != "windows"}, flush=True)
rr = np.array([r["rot_residual_deg_median"] for r in allrows])
res["all"] = {"windows_valid": len(allrows), "rot_residual_median_of_medians": round(float(np.median(rr)), 2), "rot_residual_max_of_p95": round(float(max(r["rot_residual_deg_p95"] for r in allrows)), 2),
              "pos_rms_rel_spread_median": round(float(np.median([r["pos_rms_rel_spread"] for r in allrows])), 3),
              "s_A_all": [r["s_A"] for r in allrows]}
print(res["all"])
print(write_report("c06_pose_scale" + ("_planar" if planar else ""), res, cfg, ROOT, ROOT / "reports")[0].name)
