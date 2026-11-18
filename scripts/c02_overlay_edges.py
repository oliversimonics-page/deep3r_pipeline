"""C2 integration on the five legacy recordings: (1) horizontal alignment of the projected LiDAR stripe with vertical image edges at LiDAR range
jumps, (2) a contact sheet of 20 random overlays for the visual review.

A range jump between two adjacent beams marks an occluding edge somewhere between them; the beams are ~46 px apart in the image, so a single jump
only localises the edge to +-23 px. The *median* signed offset over many jumps (peak of the image gradient energy minus the midpoint of the two
beam columns) estimates a systematic horizontal offset, and the peak-to-background ratio is compared against the same measure at shifted columns."""

import glob
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from d3p.c01_contract.legacy import from_legacy_npz  # noqa: E402
from d3p.c02_geometry import PinholeCamera, corrected_T_base_optical, project_scan  # noqa: E402
from d3p.common.config import load_config  # noqa: E402
from d3p.common.reporting import write_report  # noqa: E402

cfg = load_config(ROOT / "configs" / "pipeline.yaml")
g = cfg["geometry"]
frames_dir = os.environ.get("D3P_FRAMES", os.path.expanduser("~/deep3r_replay/frames"))
JUMP, STEP = 0.5, 6
rng = np.random.default_rng(0)
all_off, all_ratio, all_null, per_rec, cand = [], [], [], {}, []


def smooth(x, k=9):
    return np.convolve(x, np.ones(k) / k, mode="same")


for path in sorted(glob.glob(os.path.join(frames_dir, "rosbag2_*.npz"))):
    name = os.path.basename(path)[-12:-4]
    rec = from_legacy_npz(path)
    off, ratio, null, nframes = [], [], [], 0
    for f in rec.frames[::STEP]:
        img = cv2.imdecode(np.frombuffer(f.jpg, np.uint8), cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        h, w = gray.shape
        cam = PinholeCamera.from_fov(w, h, g["hfov_deg"], g["vfov_deg"])
        T = corrected_T_base_optical(f.T_base_optical, g["camera_delta_pitch_deg"], g["camera_delta_roll_deg"])
        s = f.scan
        pr = project_scan(s.ranges, s.angle_min, s.angle_increment, T, cam, lidar_z_in_base=0.122, range_min=cfg["evaluation"]["min_range_m"], range_max=8.0)
        if len(pr["index"]) < 4:
            continue
        nframes += 1
        cand.append((name, f.index, img, pr, []))
        gx = np.abs(gray[:, 2:] - gray[:, :-2])
        for a in range(len(pr["index"]) - 1):
            if pr["index"][a + 1] - pr["index"][a] != 1 or abs(pr["range"][a + 1] - pr["range"][a]) < JUMP:
                continue
            u1, u2 = pr["u"][a], pr["u"][a + 1]
            lo, hi, mid = min(u1, u2), max(u1, u2), (u1 + u2) / 2
            if hi - lo > 120 or lo < 40 or hi > w - 40:
                continue
            v = int((pr["v"][a] + pr["v"][a + 1]) / 2)
            r0, r1 = max(0, v - 150), min(h, v + 150)
            e = smooth(gx[r0:r1].mean(axis=0))
            c0, c1 = int(lo) - 15, int(hi) + 15
            peak = c0 + int(np.argmax(e[c0:c1]))
            bg = np.median(e[max(0, int(mid) - 200):int(mid) + 200]) + 1e-6
            off.append(peak - mid)
            ratio.append(e[peak] / bg)
            shift = int(rng.choice([-1, 1]) * rng.integers(80, 300))
            n0, n1 = max(0, c0 + shift), min(len(e), c1 + shift)
            if n1 - n0 > 10:
                null.append(e[n0:n1].max() / bg)
            cand[-1][4].append(mid)
    per_rec[name] = {"frames_with_stripe": nframes, "jumps": len(off),
                     "offset_px_median": round(float(np.median(off)), 1) if off else None,
                     "offset_px_iqr": [round(float(np.percentile(off, 25)), 1), round(float(np.percentile(off, 75)), 1)] if off else None,
                     "peak_ratio_median": round(float(np.median(ratio)), 2) if ratio else None, "peak_ratio_shifted_null_median": round(float(np.median(null)), 2) if null else None}
    all_off += off
    all_ratio += ratio
    all_null += null

res = {"jump_threshold_m": JUMP, "every_nth_frame": STEP, "per_recording": per_rec,
       "all": {"jumps": len(all_off), "offset_px_median": round(float(np.median(all_off)), 1), "offset_px_iqr": [round(float(np.percentile(all_off, 25)), 1), round(float(np.percentile(all_off, 75)), 1)],
               "offset_px_sem": round(float(1.2533 * np.std(all_off) / np.sqrt(len(all_off))), 2),
               "peak_ratio_median": round(float(np.median(all_ratio)), 2), "peak_ratio_shifted_null_median": round(float(np.median(all_null)), 2)},
       "camera": {"hfov_deg": g["hfov_deg"], "vfov_deg": g["vfov_deg"], "delta_pitch_deg": g["camera_delta_pitch_deg"], "delta_roll_deg": g["camera_delta_roll_deg"]}}
out_dir = ROOT / "reports"
jp, _ = write_report("c02_evidence_edges", res, cfg, ROOT, out_dir)
print(jp.name)
print(res["all"])
for k, v in per_rec.items():
    print(k, v)

# contact sheet: 20 random frames that have the stripe
pick = rng.choice(len(cand), size=min(20, len(cand)), replace=False)
tiles = []
for i in sorted(pick):
    name, idx, img, pr, mids = cand[i]
    vis = img.copy()
    for u, v, r in zip(pr["u"], pr["v"], pr["range"]):
        col = (int(255 * max(0, 1 - r / 6)), 80, int(255 * min(1, r / 6)))
        cv2.circle(vis, (int(u), int(v)), 5, col, -1)
        cv2.circle(vis, (int(u), int(v)), 6, (255, 255, 255), 1)
    for m in mids:
        cv2.line(vis, (int(m), 0), (int(m), 40), (0, 255, 255), 3)
    cv2.putText(vis, f"{name} #{idx}", (12, vis.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
    tiles.append(cv2.resize(vis, (480, 270)))
while len(tiles) % 4:
    tiles.append(np.zeros_like(tiles[0]))
sheet = np.vstack([np.hstack(tiles[r:r + 4]) for r in range(0, len(tiles), 4)])
(ROOT / "reports" / "c02_overlays").mkdir(exist_ok=True)
cv2.imwrite(str(ROOT / "reports" / "c02_overlays" / "contact_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
print("contact sheet", sheet.shape)
