"""Windows of 32 evenly spaced frames from the standing / turning-in-place segments (where the keyframe rule of C4 yields no window and the pose scale is invalid), for the VGGT-Omega run.
Segments (absolute keyframe-free frame indices of the extraction with 1 s trimmed at both ends, found from the slam poses: speed < 0.03 m/s and yaw rate < 0.03 rad/s for still,
yaw rate > 0.10 rad/s and speed < 0.05 m/s for spin): 1118 still 0-267 and 2421-2711, 1124 spin 1655-1757.
usage: c11_segments.py <recordings_dir> <out_dir>"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from d3p.c01_contract.extract import extract_recording  # noqa: E402

SEGMENTS = {"seg_1118_still_start": ("d3p_20261125_1118", 0, 267, "still"), "seg_1118_still_end": ("d3p_20261125_1118", 2421, 2711, "still"),
            "seg_1124_spin": ("d3p_20261125_1124", 1655, 1757, "spin")}
rdir, out = Path(sys.argv[1]), Path(sys.argv[2])
for seg, (rec_name, a, b, kind) in SEGMENTS.items():
    rec = extract_recording(str(rdir / rec_name / "bag"), "/mecanumbot/camera/image/compressed", "/mecanumbot/scan", tf_bag=None, skip_start=1.0, skip_end=1.0, identity_map=True)
    idx = [int(i) for i in np.round(np.linspace(a, b, 32)).astype(int)]
    d = out / seg
    d.mkdir(parents=True, exist_ok=True)
    for i in idx:
        (d / f"kf_{i:05d}.jpg").write_bytes(rec.frames[i].jpg)
    yaw = np.unwrap([np.arctan2(rec.frames[i].T_map_base[1, 0], rec.frames[i].T_map_base[0, 0]) for i in idx])
    meta = {"recording": rec_name, "kind": kind, "n_frames": len(rec.frames), "keyframes": idx,
            "windows": [{"window": 0, "keyframe_start": 0, "frame_indices": idx, "t0": float(rec.frames[idx[0]].t), "t1": float(rec.frames[idx[-1]].t), "yaw_change_deg": round(float(np.degrees(yaw[-1] - yaw[0])), 1),
                         "spread_m": 0.0, "pose_scale_valid": False, "aligned_tail": False}]}
    (d / "windows.json").write_text(json.dumps(meta, indent=1))
    print(seg, "frames", idx[0], "-", idx[-1], "yaw change", meta["windows"][0]["yaw_change_deg"], "deg")
