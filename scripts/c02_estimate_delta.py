"""Estimate the camera tilt offset (pitch, roll) of ONE recording from floor-contact edges.
For every LiDAR beam the point where the obstacle meets the floor (same x,y, height = floor) is projected into the image for each candidate
(pitch, roll) offset; the right offset puts these points on a vertical image edge (wall base / skirting / object foot).
usage: c02_estimate_delta.py <bag> <image_topic> <name> [step_s]"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from d3p.c01_contract.extract import extract_recording  # noqa: E402
from d3p.c02_geometry import PinholeCamera, corrected_T_base_optical, project_scan  # noqa: E402
from d3p.common.config import load_config  # noqa: E402
from d3p.common.reporting import write_report  # noqa: E402

cfg = load_config(ROOT / "configs" / "pipeline.yaml")
g = cfg["geometry"]
bag, topic, name = sys.argv[1:4]
step_s = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
FLOOR_Z = -0.01          # floor in the base frame (base_link is 0.01 m above the floor)
PITCH = np.arange(-8.0, 8.01, 0.25)
ROLL = np.arange(-5.0, 5.01, 0.5)
cam = PinholeCamera.from_fov(1280, 720, g["hfov_deg"], g["vfov_deg"])
sel, n_all = [], 0
for one in bag.split(","):                      # several bags with the same neck pose can be pooled: comma-separated
    rec = extract_recording(one, topic, "/mecanumbot/scan", identity_map=True)
    fps = 1 / np.median(np.diff([f.t for f in rec.frames]))
    sel += rec.frames[:: max(1, int(round(fps * step_s)))]
    n_all += len(rec.frames)
print("frames used", len(sel), "of", n_all, flush=True)


def score_frame(f):
    img = cv2.imdecode(np.frombuffer(f.jpg, np.uint8), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    gy = np.abs(cv2.Sobel(cv2.GaussianBlur(img, (0, 0), 2.0), cv2.CV_32F, 0, 1, ksize=3))
    gy /= gy.mean() + 1e-6
    s = f.scan
    P = {}
    for pi, p in enumerate(PITCH):
        for ri, r in enumerate(ROLL):
            T = corrected_T_base_optical(f.T_base_optical, p, r)
            pr = project_scan(s.ranges, s.angle_min, s.angle_increment, T, cam, lidar_z_in_base=FLOOR_Z, range_min=0.6, range_max=5.0)
            P[(pi, ri)] = dict(zip(pr["index"].tolist(), zip(pr["u"], pr["v"])))
    common = set.intersection(*[set(d) for d in P.values()])       # beams visible under every candidate
    common = [i for i in common if all(2 <= P[k][i][1] < 718 and 2 <= P[k][i][0] < 1278 for k in P)]
    if len(common) < 6:
        return None
    S = np.zeros((len(PITCH), len(ROLL)))
    for (pi, ri), d in P.items():
        S[pi, ri] = np.mean([gy[int(round(d[i][1])), int(round(d[i][0]))] for i in common])
    return S


scores = [s for s in (score_frame(f) for f in sel) if s is not None]
A = np.array(scores)
print("usable frames", len(A), flush=True)


def best(M):
    pi, ri = np.unravel_index(int(np.argmax(M)), M.shape)
    return float(PITCH[pi]), float(ROLL[ri])


mean = A.mean(axis=0)
bp, br = best(mean)
rng = np.random.default_rng(0)
boot = np.array([best(A[rng.integers(0, len(A), len(A))].mean(axis=0)) for _ in range(300)])
res = {"recording": name, "frames_used": int(len(A)), "step_s": step_s,
       "camera_delta_pitch_deg": round(bp, 2), "camera_delta_roll_deg": round(br, 2),
       "bootstrap_sd_pitch_deg": round(float(boot[:, 0].std()), 2), "bootstrap_sd_roll_deg": round(float(boot[:, 1].std()), 2),
       "bootstrap_95pct_pitch_deg": [round(float(np.percentile(boot[:, 0], 2.5)), 2), round(float(np.percentile(boot[:, 0], 97.5)), 2)],
       "bootstrap_95pct_roll_deg": [round(float(np.percentile(boot[:, 1], 2.5)), 2), round(float(np.percentile(boot[:, 1], 97.5)), 2)],
       "score_at_best": round(float(mean.max()), 3), "score_at_best_roll_row_mean_over_pitch": round(float(mean.mean()), 3),
       "score_at_configured_legacy_delta": round(float(mean[int(np.argmin(abs(PITCH - g["camera_delta_pitch_deg"]))), int(np.argmin(abs(ROLL - g["camera_delta_roll_deg"])))]), 3),
       "pitch_profile_at_best_roll": {f"{p:+.2f}": round(float(v), 3) for p, v in zip(PITCH[::4], mean[:, int(np.argmin(abs(ROLL - br)))][::4])},
       "method": "floor-contact points of the LiDAR beams (0.6-5 m) vs vertical image edge energy; grid search; bootstrap over frames"}
print(json.dumps(res, indent=1))
print(write_report(f"c02_camera_delta_{name}", res, cfg, ROOT, ROOT / "reports")[0].name)
