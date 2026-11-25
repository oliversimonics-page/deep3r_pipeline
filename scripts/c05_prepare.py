"""C5 step 1 (CPU, pipeline venv): windows + keyframe JPEGs of one recording for the GPU step.
usage: c05_prepare.py <bag_dir> <name> <out_dir>   ->  <out_dir>/<name>/windows.json and kf_<frame>.jpg (the jpegs are the camera's own, unmodified)"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from d3p.c01_contract.extract import extract_recording  # noqa: E402
from d3p.c04_windowing import build_windows  # noqa: E402
from d3p.common.config import load_config  # noqa: E402

bag, name, out = sys.argv[1:4]
w = load_config(ROOT / "configs" / "pipeline.yaml")["windowing"]
rec = extract_recording(bag, "/mecanumbot/camera/image/compressed", "/mecanumbot/scan", skip_start=1.0, skip_end=1.0, identity_map=True)
res = build_windows(rec.frames, w["window"], w["overlap"], w["min_spread_m"], w["keyframe_min_dist_m"], w["keyframe_min_yaw_deg"])
d = Path(out) / name
d.mkdir(parents=True, exist_ok=True)
for k in res["keyframes"]:
    (d / f"kf_{k:05d}.jpg").write_bytes(rec.frames[k].jpg)
(d / "windows.json").write_text(json.dumps({"recording": name, **res}, indent=1))
print(name, "frames", res["n_frames"], "keyframes", len(res["keyframes"]), "windows", len(res["windows"]))
