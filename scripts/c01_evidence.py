"""C1 gate evidence on the legacy recordings: contract validation + histogram of the scan time offsets, written as a report."""
import glob
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from d3p.c01_contract.legacy import from_legacy_npz  # noqa: E402
from d3p.c01_contract.validate import validate_recording  # noqa: E402
from d3p.common.config import load_config  # noqa: E402
from d3p.common.reporting import write_report  # noqa: E402

frames = os.environ.get("D3P_FRAMES", os.path.expanduser("~/deep3r_replay/frames"))
res = {}
edges = np.arange(-0.10, 0.1001, 0.02)
for p in sorted(glob.glob(os.path.join(frames, "rosbag2_*.npz"))):
    name = os.path.basename(p)[-12:-4]
    rec = from_legacy_npz(p)
    dt = np.array([f.scan_dt_header for f in rec.frames])
    t = np.array([f.t for f in rec.frames])
    res[name] = {"frames": len(rec.frames), "contract_problems": len(validate_recording(rec)),
                 "scan_dt_ms_max_abs": round(float(np.abs(dt).max() * 1000), 1),
                 "scan_dt_hist_20ms_bins_-100..100": np.histogram(dt, bins=edges)[0].tolist(),
                 "image_fps_median": round(float(1 / np.median(np.diff(t))), 2),
                 "beams_min_max": [min(len(f.scan.ranges) for f in rec.frames), max(len(f.scan.ranges) for f in rec.frames)]}
cfg = load_config(ROOT / "configs" / "pipeline.yaml")
jp, _ = write_report("c01_evidence_legacy", res, cfg, ROOT, ROOT / "reports")
print(jp.name)
for k, v in res.items():
    print(k, v)
