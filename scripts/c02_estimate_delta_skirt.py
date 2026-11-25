"""Camera tilt offset (pitch, roll) from floor-contact edges, with a skirting-board model.
The first estimator (c02_estimate_delta.py) locked onto the TOP edge of the dark skirting board along the walls (it is the stronger edge), so its floor
contact points sat too high. Here every beam's floor contact (height 0) and a second edge at height h above the floor (the skirting top) must both
lie on image edges; h is fitted together with pitch and roll. h = 0 is the old model.
usage: c02_estimate_delta_skirt.py <bag[,bag...]> <image_topic> <name> [step_s]"""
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
step_s = float(sys.argv[4]) if len(sys.argv) > 4 else 3.0
FLOOR_Z = -0.01
PITCH = np.arange(-5.0, 4.01, 0.25)
ROLL = np.arange(-4.0, 1.01, 0.5)
H = [0.0, 0.08]                      # skirting height candidates (0 = single-edge model); 0.04-0.10 scored lower in the first run
cam = PinholeCamera.from_fov(1280, 720, g["hfov_deg"], g["vfov_deg"])
sel = []
for one in bag.split(","):
    rec = extract_recording(one, topic, "/mecanumbot/scan", identity_map=True)
    fps = 1 / np.median(np.diff([f.t for f in rec.frames]))
    sel += rec.frames[:: max(1, int(round(fps * step_s)))]
print("frames", len(sel), flush=True)


def sample(gy, u, v):
    r = int(round(v))
    return float(gy[max(0, r - 1):r + 2, int(round(u))].mean())


def score_frame(f):
    img = cv2.imdecode(np.frombuffer(f.jpg, np.uint8), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    gy = np.abs(cv2.Sobel(cv2.GaussianBlur(img, (0, 0), 2.0), cv2.CV_32F, 0, 1, ksize=3))
    gy /= gy.mean() + 1e-6
    s = f.scan
    P = {}
    for pi, p in enumerate(PITCH):
        for ri, r in enumerate(ROLL):
            T = corrected_T_base_optical(f.T_base_optical, p, r)
            for hi, h in enumerate(H):
                pr = project_scan(s.ranges, s.angle_min, s.angle_increment, T, cam, lidar_z_in_base=FLOOR_Z + h, range_min=0.6, range_max=5.0)
                P[(pi, ri, hi)] = dict(zip(pr["index"].tolist(), zip(pr["u"], pr["v"])))
    common = set.intersection(*[set(d) for d in P.values()])
    common = [i for i in common if all(3 <= P[k][i][1] < 716 and 2 <= P[k][i][0] < 1278 for k in P)]
    if len(common) < 6:
        return None
    E = {k: np.array([sample(gy, *P[k][i]) for i in common]) for k in P}
    S = np.zeros((len(PITCH), len(ROLL), len(H)))
    for pi in range(len(PITCH)):
        for ri in range(len(ROLL)):
            floor_edge = E[(pi, ri, 0)]
            for hi in range(len(H)):
                S[pi, ri, hi] = floor_edge.mean() if hi == 0 else 0.5 * (floor_edge.mean() + E[(pi, ri, hi)].mean())
    return S


A = np.array([x for x in (score_frame(f) for f in sel) if x is not None])
print("usable frames", len(A), flush=True)


def best(M):
    pi, ri, hi = np.unravel_index(int(np.argmax(M)), M.shape)
    return float(PITCH[pi]), float(ROLL[ri]), float(H[hi])


mean = A.mean(axis=0)
bp, br, bh = best(mean)
rng = np.random.default_rng(0)
boot = np.array([best(A[rng.integers(0, len(A), len(A))].mean(axis=0)) for _ in range(200)])
single = mean[:, :, 0]
sp, sr = np.unravel_index(int(np.argmax(single)), single.shape)
res = {"recording": name, "frames_used": int(len(A)), "step_s": step_s,
       "camera_delta_pitch_deg": bp, "camera_delta_roll_deg": br, "skirting_height_m": bh,
       "bootstrap_sd": {"pitch": round(float(boot[:, 0].std()), 2), "roll": round(float(boot[:, 1].std()), 2), "skirting_m": round(float(boot[:, 2].std()), 3)},
       "bootstrap_skirting_height_counts": {f"{h:.2f}": int(np.sum(boot[:, 2] == h)) for h in H},
       "score_two_edge_model": round(float(mean.max()), 3),
       "single_edge_model_best": {"pitch": float(PITCH[sp]), "roll": float(ROLL[sr]), "score": round(float(single.max()), 3)},
       "score_by_skirting_height_at_best_pitch_roll": {f"{h:.2f}": round(float(mean[int(np.argmin(abs(PITCH - bp))), int(np.argmin(abs(ROLL - br))), hi]), 3) for hi, h in enumerate(H)},
       "method": "floor contact (height 0) and a second edge at height h (skirting top) of the LiDAR beams (0.6-5 m) vs vertical image edge energy; grid search over pitch, roll, h"}
print(json.dumps(res, indent=1))
print(write_report(f"c02_camera_delta_skirt_{name}", res, cfg, ROOT, ROOT / "reports")[0].name)
