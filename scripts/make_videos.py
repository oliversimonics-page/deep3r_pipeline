"""MP4 video of each recording from the camera's own JPEG frames (30 fps, 1280x720), with a small time / frame label. usage: make_videos.py <recordings_dir> <out_dir> [--stripe]
--stripe also draws the LiDAR stripe (the scan points projected into the image with the corrected camera pose, red = scan plane) and writes <name>_lidar.mp4."""
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from d3p.c01_contract.extract import extract_recording  # noqa: E402
from d3p.c02_geometry import PinholeCamera, corrected_T_base_optical, project_scan  # noqa: E402
from d3p.common.config import load_config  # noqa: E402

cfg = load_config(ROOT / "configs" / "pipeline.yaml")
g = cfg["geometry"]
rdir, out = Path(sys.argv[1]), Path(sys.argv[2])
stripe = "--stripe" in sys.argv
d = yaml.safe_load(open(ROOT / "datasets" / "robot_20261125_camera.yaml"))["pooled"]
cam = PinholeCamera.from_fov(1280, 720, g["hfov_deg"], g["vfov_deg"])
out.mkdir(parents=True, exist_ok=True)
for name in sorted(p.name for p in rdir.iterdir() if p.is_dir()):
    rec = extract_recording(str(rdir / name / "bag"), "/mecanumbot/camera/image/compressed", "/mecanumbot/scan", skip_start=0.0, skip_end=0.0, identity_map=True)
    for with_stripe in ([False, True] if stripe else [False]):
        path = out / f"{name}{'_lidar' if with_stripe else ''}.mp4"
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (1280, 720))
        if not vw.isOpened():
            raise SystemExit("OpenCV cannot write mp4v here")
        t0 = rec.frames[0].t
        for f in rec.frames:
            img = cv2.imdecode(np.frombuffer(f.jpg, np.uint8), cv2.IMREAD_COLOR)
            if with_stripe:
                T = corrected_T_base_optical(f.T_base_optical, d["camera_delta_pitch_deg"], d["camera_delta_roll_deg"])
                pr = project_scan(f.scan.ranges, f.scan.angle_min, f.scan.angle_increment, T, cam, lidar_z_in_base=g["lidar_height_m"] - 0.01, range_min=0.25, range_max=8.0)
                for u, v in zip(pr["u"], pr["v"]):
                    cv2.circle(img, (int(u), int(v)), 6, (0, 0, 255), -1)
            cv2.putText(img, f"{f.t - t0:6.1f} s   #{f.index}", (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
            vw.write(img)
        vw.release()
        print(path.name, f"{path.stat().st_size / 1e6:.0f} MB", len(rec.frames), "frames", flush=True)
