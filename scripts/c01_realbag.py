"""C1 integration on a real rosbag2 (room_1512): extract with the SLAM map->odom from a second bag, validate, measure rates and sector-time offsets."""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from d3p.c01_contract.extract import extract_recording  # noqa: E402
from d3p.c01_contract.validate import validate_recording  # noqa: E402

bag = sys.argv[1]
tf_bag = sys.argv[2]
skip_start, skip_end = float(sys.argv[3]), float(sys.argv[4])
t0 = time.time()
rec = extract_recording(bag, "/mecanumbot/cam_people_detections/debug_image/compressed", "/mecanumbot/scan", tf_bag=tf_bag,
                        skip_start=skip_start, skip_end=skip_end)
print("extract seconds: %.1f" % (time.time() - t0))
print({k: v for k, v in rec.meta.items()})
print("contract problems:", validate_recording(rec)[:5])
fr = rec.frames
t = np.array([f.t for f in fr])
dth = np.array([f.scan_dt_header for f in fr]); dse = np.array([f.scan_dt_sector for f in fr])
print("frames", len(fr), "span %.1f s" % (t[-1] - t[0]), "fps median %.2f" % (1 / np.median(np.diff(t))), "fps mean %.2f" % ((len(t) - 1) / (t[-1] - t[0])))
print("scan_dt_header ms: median %.1f  max|.| %.1f" % (1000 * np.median(dth), 1000 * np.abs(dth).max()))
print("scan_dt_sector ms: median %.1f  max|.| %.1f" % (1000 * np.nanmedian(dse), 1000 * np.nanmax(np.abs(dse))))
s = fr[0].scan
print("scan: beams", len(s.ranges), "angle_inc deg %.3f" % np.degrees(s.angle_increment), "time_inc", s.time_increment, "scan_time", s.scan_time, "range", s.range_min, s.range_max)
print("valid beams median %.0f of %d" % (np.median([np.isfinite(f.scan.ranges).sum() for f in fr]), len(s.ranges)))
ty = np.array([np.degrees(np.arcsin(np.clip(f.T_base_optical[2, 2], -1, 1))) for f in fr])
print("camera pitch deg (from T_base_optical) min/max %.1f / %.1f" % (ty.min(), ty.max()))

from d3p.common.config import load_config  # noqa: E402
from d3p.common.reporting import write_report  # noqa: E402
cfg = load_config(ROOT / "configs" / "pipeline.yaml")
res = {"frames": len(fr), "images_in_bag": rec.meta["images_in_bag"], "images_after_trim": rec.meta["images_after_trim"],
       "trim_s": [skip_start, skip_end], "contract_problems": len(validate_recording(rec, min_image_fps=cfg["contract"]["min_image_fps"])),
       "image_fps_median": round(float(1 / np.median(np.diff(t))), 2),
       "scan_dt_header_ms": {"median": round(float(1000 * np.median(dth)), 1), "max_abs": round(float(1000 * np.abs(dth).max()), 1)},
       "scan_dt_sector_ms": {"median": round(float(1000 * np.nanmedian(dse)), 1), "max_abs": round(float(1000 * np.nanmax(np.abs(dse))), 1)},
       "scan": {"beams": len(s.ranges), "angle_increment_deg": round(float(np.degrees(s.angle_increment)), 3), "scan_time_s": round(s.scan_time, 4),
                "driver_range_min_max": [s.range_min, s.range_max], "valid_beams_median": int(np.median([np.isfinite(f.scan.ranges).sum() for f in fr]))},
       "camera_pitch_deg_min_max": [round(float(ty.min()), 2), round(float(ty.max()), 2)]}
print(write_report("c01_evidence_room1512", res, cfg, ROOT, ROOT / "reports")[0].name)
