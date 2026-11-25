"""C4 evidence on the three recordings: windows per keyframe rule, share of windows where the pose-based scale (A) is invalid, spread distribution.
usage: c04_windows_report.py <bag> [...]   (the bags of data/recordings/robot_20261125)"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from d3p.c01_contract.extract import extract_recording  # noqa: E402
from d3p.c04_windowing import build_windows  # noqa: E402
from d3p.common.config import load_config  # noqa: E402
from d3p.common.reporting import write_report  # noqa: E402

cfg = load_config(ROOT / "configs" / "pipeline.yaml")
w = cfg["windowing"]
RULES = {"uniform_every_4th": dict(uniform_step=4), "uniform_every_15th": dict(uniform_step=15),
         "motion_0.03m_2deg": dict(min_dist=0.03, min_yaw_deg=2.0), "motion_0.05m_3deg": dict(min_dist=0.05, min_yaw_deg=3.0),
         "motion_0.08m_5deg": dict(min_dist=0.08, min_yaw_deg=5.0), "motion_0.10m_8deg": dict(min_dist=0.10, min_yaw_deg=8.0)}
res = {"rules": list(RULES), "window": w["window"], "overlap": w["overlap"], "min_spread_m": w["min_spread_m"]}
for bag in sys.argv[1:]:
    name = Path(bag).parent.name
    rec = extract_recording(bag, "/mecanumbot/camera/image/compressed", "/mecanumbot/scan", skip_start=1.0, skip_end=1.0, identity_map=True)
    res[name] = {"frames": len(rec.frames)}
    for rname, kw in RULES.items():
        out = build_windows(rec.frames, w["window"], w["overlap"], w["min_spread_m"], **kw)
        wins = out["windows"]
        sp = np.array([x["spread_m"] for x in wins]) if wins else np.array([])
        res[name][rname] = {"keyframes": len(out["keyframes"]), "windows": len(wins), "tail_windows": sum(x["aligned_tail"] for x in wins),
                            "a_invalid": int(sum(not x["pose_scale_valid"] for x in wins)),
                            "a_invalid_share": round(float(np.mean([not x["pose_scale_valid"] for x in wins])), 3) if wins else None,
                            "spread_m_min_median_max": [round(float(f(sp)), 3) for f in (np.min, np.median, np.max)] if len(sp) else None,
                            "window_duration_s_median": round(float(np.median([x["t1"] - x["t0"] for x in wins])), 1) if wins else None}
        print(name, rname, res[name][rname], flush=True)
    chosen = build_windows(rec.frames, w["window"], w["overlap"], w["min_spread_m"], w["keyframe_min_dist_m"], w["keyframe_min_yaw_deg"])
    res[name]["configured_rule_windows_sha"] = __import__("hashlib").sha256(json.dumps(chosen, sort_keys=True).encode()).hexdigest()[:16]
print(write_report("c04_windows", res, cfg, ROOT, ROOT / "reports")[0].name)
