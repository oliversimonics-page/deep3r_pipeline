"""C1 (+ C2 stripe visibility) evidence for a rosbag2 recording.
usage: c01_bag_evidence.py <name> <bag_dir> <tf_bag_dir|-> <image_topic> <skip_start_s> <skip_end_s> [min_fps_override]
tf_bag '-' = no SLAM transforms available: the odom frame is used as the map frame."""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from d3p.c01_contract.extract import extract_recording  # noqa: E402
from d3p.c01_contract.validate import validate_recording  # noqa: E402
from d3p.c02_geometry import PinholeCamera, corrected_T_base_optical, project_scan  # noqa: E402
from d3p.common.config import load_config  # noqa: E402
from d3p.common.reporting import write_report  # noqa: E402

name, bag, tfb, topic, s0, s1 = sys.argv[1:7]
cfg = load_config(ROOT / "configs" / "pipeline.yaml")
g = cfg["geometry"]
min_fps = cfg["contract"]["min_image_fps"]
t0 = time.time()
rec = extract_recording(bag, topic, "/mecanumbot/scan", tf_bag=None if tfb == "-" else tfb, skip_start=float(s0), skip_end=float(s1), identity_map=(tfb == "-"))
print("extract seconds: %.1f" % (time.time() - t0), rec.meta)
fr = rec.frames
t = np.array([f.t for f in fr])
dth = np.array([f.scan_dt_header for f in fr])
dse = np.array([f.scan_dt_sector for f in fr])
pitch = np.array([np.degrees(np.arcsin(np.clip(f.T_base_optical[2, 2], -1, 1))) for f in fr])
cam = PinholeCamera.from_fov(g["image_width"], g["image_height"], g["hfov_deg"], g["vfov_deg"])
vis = []
for f in fr[::10]:
    T = corrected_T_base_optical(f.T_base_optical, g["camera_delta_pitch_deg"], g["camera_delta_roll_deg"])
    s = f.scan
    pr = project_scan(s.ranges, s.angle_min, s.angle_increment, T, cam, lidar_z_in_base=0.122, range_min=cfg["evaluation"]["min_range_m"], range_max=8.0)
    vis.append(len(pr["index"]))
vis = np.array(vis)
res = {"recording": name, "map_frame": rec.meta["map_frame"], "frames": len(fr), "images_in_bag": rec.meta["images_in_bag"], "images_after_trim": rec.meta["images_after_trim"],
       "dropped": rec.meta["dropped"], "trim_s": [float(s0), float(s1)],
       "contract_problems_at_configured_min_fps": validate_recording(rec, min_image_fps=min_fps)[:5],
       "meets_25_fps": validate_recording(rec, min_image_fps=25) == [],
       "image_fps_median": round(float(1 / np.median(np.diff(t))), 2), "image_fps_mean": round(float((len(t) - 1) / (t[-1] - t[0])), 2),
       "image_gap_ms_max": round(float(1000 * np.diff(t).max()), 1),
       "scan_dt_header_ms": {"median": round(float(1000 * np.median(dth)), 1), "max_abs": round(float(1000 * np.abs(dth).max()), 1)},
       "scan_dt_sector_ms": {"median": round(float(1000 * np.nanmedian(dse)), 1), "max_abs": round(float(1000 * np.nanmax(np.abs(dse))), 1)},
       "camera_pitch_deg_from_tf": {"min": round(float(pitch.min()), 2), "max": round(float(pitch.max()), 2), "pct_frames_within_0.5deg_of_median": round(float(100 * np.mean(np.abs(pitch - np.median(pitch)) < 0.5)), 1)},
       "stripe_visible": {"frames_sampled": int(len(vis)), "median_points_in_image": int(np.median(vis)), "pct_frames_with_ge_8_points": round(float(100 * np.mean(vis >= 8)), 1)}}
print(write_report(f"c01_evidence_{name}", res, cfg, ROOT, ROOT / "reports")[0].name)
for k, v in res.items():
    print(k, v)
