"""20 random frames (seeded) of the three recordings with the stripe (red) and floor contact (green) at a given camera delta: the C2 visual-review sheet.
usage: c02_random_sheet.py <out.jpg> <pitch> <roll> <bag> [...]"""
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
out, pitch, roll, bags = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4:]
cam = PinholeCamera.from_fov(1280, 720, g["hfov_deg"], g["vfov_deg"])
pool = []
for b in bags:
    rec = extract_recording(b, "/mecanumbot/camera/image/compressed", "/mecanumbot/scan", skip_start=1.0, skip_end=1.0, identity_map=True)
    pool += [(Path(b).parent.name[-4:], i, f) for i, f in enumerate(rec.frames)]
pick = np.random.default_rng(0).choice(len(pool), 20, replace=False)
tiles = []
for k in sorted(pick):
    tag, i, f = pool[k]
    img = cv2.imdecode(np.frombuffer(f.jpg, np.uint8), cv2.IMREAD_COLOR)
    T = corrected_T_base_optical(f.T_base_optical, pitch, roll)
    for z, col in ((0.122, (0, 0, 255)), (-0.01, (0, 255, 0))):
        pr = project_scan(f.scan.ranges, f.scan.angle_min, f.scan.angle_increment, T, cam, lidar_z_in_base=z, range_min=0.25, range_max=8.0)
        for u, v in zip(pr["u"], pr["v"]):
            cv2.circle(img, (int(u), int(v)), 6, col, -1)
    cv2.putText(img, f"{tag} #{i}", (14, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 4)
    tiles.append(cv2.resize(img, (480, 270)))
cv2.imwrite(out, np.vstack([np.hstack(tiles[r:r + 4]) for r in range(0, 20, 4)]), [cv2.IMWRITE_JPEG_QUALITY, 88])
print("wrote", out)
