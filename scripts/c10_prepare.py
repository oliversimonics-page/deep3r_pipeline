"""C10 inputs for MapAnything (the GPU job reads these): per window of the three recordings, at the model resolution 518x294 (images are resized in the job from the same keyframe jpgs):
K (centred pinhole of the calibrated FOV, scaled), T_map_cam (slam pose x corrected camera extrinsic, one per keyframe), sparse (S,294,518) float16 = LiDAR stripe depth (z along the optical axis, metres,
0 elsewhere). Only beams of the 'input' angular sectors (even 10-degree blocks of the scan angle) go into `sparse`; the odd sectors stay unseen and are used for scoring by c10_report.py.
usage: c10_prepare.py <windows_dir> <recordings_dir> <slam_dir> <out_dir>"""
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from d3p.c01_contract.extract import extract_recording  # noqa: E402
from d3p.c02_geometry import PinholeCamera, corrected_T_base_optical, project_scan  # noqa: E402
from d3p.common.config import load_config  # noqa: E402

W, H = 518, 294
SECTOR_DEG = 10.0
cfg = load_config(ROOT / "configs" / "pipeline.yaml")
g, st = cfg["geometry"], cfg["stripe"]
wdir, rdir, sdir, out = (Path(a) for a in sys.argv[1:5])
d = yaml.safe_load(open(ROOT / "datasets" / "robot_20261125_camera.yaml"))["pooled"]
cam = PinholeCamera.from_fov(g["image_width"], g["image_height"], g["hfov_deg"], g["vfov_deg"])
sx, sy = W / g["image_width"], H / g["image_height"]
K = np.array([[cam.fx * sx, 0, cam.cx * sx], [0, cam.fy * sy, cam.cy * sy], [0, 0, 1.0]])


def input_sector(bearing):
    return (np.floor(np.degrees(bearing) / SECTOR_DEG).astype(int) % 2) == 0


for name in sorted(p.name for p in wdir.iterdir() if p.is_dir()):
    meta = json.load(open(wdir / name / "windows.json"))
    rec = extract_recording(str(rdir / name / "bag"), "/mecanumbot/camera/image/compressed", "/mecanumbot/scan", tf_bag=str(sdir / ("slam_tf_" + name[-4:])), skip_start=1.0, skip_end=1.0)
    (out / name).mkdir(parents=True, exist_ok=True)
    for w in meta["windows"]:
        fr = [rec.frames[i] for i in w["frame_indices"]]
        T_bo = [corrected_T_base_optical(f.T_base_optical, d["camera_delta_pitch_deg"], d["camera_delta_roll_deg"]) for f in fr]
        sparse = np.zeros((len(fr), H, W), np.float16)
        for k, f in enumerate(fr):
            pr = project_scan(f.scan.ranges, f.scan.angle_min, f.scan.angle_increment, T_bo[k], cam, lidar_z_in_base=g["lidar_height_m"] - 0.01, range_min=st["min_range_m"], range_max=st["max_range_m"])
            m = input_sector(pr["bearing"])
            u, v = np.round(pr["u"][m] * sx).astype(int), np.round(pr["v"][m] * sy).astype(int)
            ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
            sparse[k, v[ok], u[ok]] = pr["depth"][m][ok]
        np.savez_compressed(out / name / f"window_{w['window']:03d}.npz", frame_indices=np.array(w["frame_indices"]), K=K, T_map_cam=np.array([f.T_map_base @ t for f, t in zip(fr, T_bo)]), sparse=sparse)
        print(name[-4:], w["window"], "stripe pixels per view (median)", int(np.median((sparse > 0).sum(axis=(1, 2)))), flush=True)
