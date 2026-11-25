"""Neck repeatability: vertical/horizontal image shift (phase correlation of the mean of 15 frames) of the same static scene for repeated approaches
to one neck command. 1 deg of camera pitch is about 25 px at 1280x720 / 27.9 deg vfov. usage: neck_repeatability.py <dir with bags> <reference bag name>"""
import sys
from pathlib import Path
import cv2
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from d3p.c01_contract.extract import read_bag  # noqa: E402
d, ref = Path(sys.argv[1]), sys.argv[2]
topic = "/mecanumbot/camera/image/compressed"
def mean_img(p):
    data, _ = read_bag(p, [topic])
    msgs = [m for _t, m in data[topic]][-45::3]
    ims = [cv2.imdecode(np.frombuffer(bytes(m.data), np.uint8), cv2.IMREAD_GRAYSCALE).astype(np.float32) for m in msgs]
    return np.mean(ims, axis=0), len(ims)
imgs = {p.name: mean_img(p) for p in sorted(d.iterdir()) if p.is_dir()}
r = imgs[ref][0]
win = cv2.createHanningWindow(r.shape[::-1], cv2.CV_32F)
f_px = 360 / np.tan(np.radians(27.9 / 2))
for n, (im, k) in imgs.items():
    (dx, dy), resp = cv2.phaseCorrelate(r, im, win)
    print(f"{n:12s} frames {k:2d}  dy {dy:+6.2f} px = {np.degrees(np.arctan(dy / f_px)):+5.2f} deg   dx {dx:+6.2f} px   response {resp:.2f}   mean brightness {im.mean():.0f}")
