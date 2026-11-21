"""Overlay of the LiDAR stripe (scan plane) and its floor-contact points for a chosen camera delta. usage: c02_delta_check.py <bag> <topic> <out.jpg> <pitch> <roll> <frame idx...>"""
import sys
from pathlib import Path
import cv2
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from d3p.c01_contract.extract import extract_recording  # noqa: E402
from d3p.c02_geometry import PinholeCamera, corrected_T_base_optical, project_scan  # noqa: E402
from d3p.common.config import load_config  # noqa: E402
g = load_config(ROOT / "configs" / "pipeline.yaml")["geometry"]
bag, topic, out, pitch, roll = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5])
rec = extract_recording(bag, topic, "/mecanumbot/scan", identity_map=True)
cam = PinholeCamera.from_fov(1280, 720, g["hfov_deg"], g["vfov_deg"])
tiles = []
for i in [int(a) for a in sys.argv[6:]]:
    f = rec.frames[i]
    img = cv2.imdecode(np.frombuffer(f.jpg, np.uint8), cv2.IMREAD_COLOR)
    T = corrected_T_base_optical(f.T_base_optical, pitch, roll)
    s = f.scan
    for z, col in ((0.122, (0, 0, 255)), (-0.01, (0, 255, 0))):
        pr = project_scan(s.ranges, s.angle_min, s.angle_increment, T, cam, lidar_z_in_base=z, range_min=0.25, range_max=8.0)
        for u, v in zip(pr["u"], pr["v"]):
            cv2.circle(img, (int(u), int(v)), 4, col, -1)
    cv2.putText(img, f"#{i} delta pitch {pitch:+.2f} roll {roll:+.2f}  red=scan plane, green=floor contact", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    tiles.append(cv2.resize(img, (960, 540)))
cv2.imwrite(out, np.vstack([np.hstack(tiles[r:r + 2]) for r in range(0, len(tiles) - len(tiles) % 2, 2)]), [cv2.IMWRITE_JPEG_QUALITY, 90])
print("wrote", out)
