"""Draw the projected LiDAR stripe for several camera pitch offsets on the same frames, to see which offset puts the stripe where the physical
13.2 cm-high scan plane should be (above the floor/wall boundary). usage: c02_pitch_sweep.py <bag> <topic> <out.jpg> <frame_idx...>"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from d3p.c01_contract.extract import extract_recording  # noqa: E402
from d3p.c02_geometry import PinholeCamera, corrected_T_base_optical, project_scan  # noqa: E402
from d3p.common.config import load_config  # noqa: E402

cfg = load_config(ROOT / "configs" / "pipeline.yaml")
g = cfg["geometry"]
bag, topic, out = sys.argv[1], sys.argv[2], sys.argv[3]
idxs = [int(a) for a in sys.argv[4:]]
rec = extract_recording(bag, topic, "/mecanumbot/scan", identity_map=True)
cam = PinholeCamera.from_fov(1280, 720, g["hfov_deg"], g["vfov_deg"])
COLORS = {0.0: (0, 0, 255), 3.0: (0, 200, 255), 6.57: (255, 255, 0), -3.0: (255, 0, 255), -6.0: (0, 255, 0)}   # BGR
tiles = []
for i in idxs:
    f = rec.frames[i]
    img = cv2.imdecode(np.frombuffer(f.jpg, np.uint8), cv2.IMREAD_COLOR)
    for d, col in COLORS.items():
        T = corrected_T_base_optical(f.T_base_optical, d, g["camera_delta_roll_deg"])
        s = f.scan
        pr = project_scan(s.ranges, s.angle_min, s.angle_increment, T, cam, lidar_z_in_base=0.122, range_min=0.25, range_max=8.0)
        for u, v in zip(pr["u"], pr["v"]):
            cv2.circle(img, (int(u), int(v)), 4, col, -1)
        if len(pr["v"]):
            cv2.putText(img, f"delta pitch {d:+.2f} deg: row {np.median(pr['v']):.0f}", (12, 40 + 34 * list(COLORS).index(d)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)
    tiles.append(cv2.resize(img, (960, 540)))
cv2.imwrite(out, np.vstack([np.hstack(tiles[r:r + 2]) for r in range(0, len(tiles) - len(tiles) % 2, 2)]) if len(tiles) > 1 else tiles[0], [cv2.IMWRITE_JPEG_QUALITY, 90])
print("tf pitch (deg):", round(float(np.degrees(np.arcsin(rec.frames[idxs[0]].T_base_optical[2, 2]))), 2), "wrote", out)
