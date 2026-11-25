"""Histogram of the image-scan time offsets (sector time and header time) of the three recordings -> report. usage: c01_dt_histogram.py <bag> [...]"""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from d3p.c01_contract.extract import extract_recording  # noqa: E402
from d3p.common.config import load_config  # noqa: E402
from d3p.common.reporting import write_report  # noqa: E402
cfg = load_config(ROOT / "configs" / "pipeline.yaml")
edges = np.arange(-100, 101, 10)
res = {"bin_edges_ms": edges.tolist()}
for bag in sys.argv[1:]:
    rec = extract_recording(bag, "/mecanumbot/camera/image/compressed", "/mecanumbot/scan", skip_start=1.0, skip_end=1.0, identity_map=True)
    name = Path(bag).parent.name
    for key, attr in (("sector", "scan_dt_sector"), ("header", "scan_dt_header")):
        v = 1000 * np.array([getattr(f, attr) for f in rec.frames])
        h, _ = np.histogram(v, bins=edges)
        res[f"{name}_{key}"] = {"counts": h.tolist(), "median_ms": round(float(np.nanmedian(v)), 2), "max_abs_ms": round(float(np.nanmax(np.abs(v))), 1), "n": int(np.isfinite(v).sum())}
print(write_report("c01_dt_histogram", res, cfg, ROOT, ROOT / "reports")[0].name)
for k, v in res.items():
    if k != "bin_edges_ms": print(k, v["median_ms"], v["max_abs_ms"])
