"""C2 evidence on several recordings: (1) horizontal alignment of the projected LiDAR stripe with the image, estimated by cross-correlating,
over many frames, the LiDAR range-jump signal J(u) with the image edge-energy profile E(u); (2) contact sheets of overlays for the visual review.

Why a correlation: a single range jump only localises an occluding edge to +-23 px (the beams are ~46 px apart), but the correlation of J and E
accumulated over hundreds of frames peaks at the systematic horizontal offset. The lag of the peak is the offset estimate (positive: image edge
lies to the RIGHT of the projected jump); the peak is compared with the correlation at lags beyond 100 px (background).

usage: c02_evidence.py  legacy:<frames_dir>  bag:<name>:<bag_dir>:<tf_bag_dir|->:<image_topic>:<skip_start>:<skip_end>   ...
"""

import glob
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from d3p.c01_contract.extract import extract_recording  # noqa: E402
from d3p.c01_contract.legacy import from_legacy_npz  # noqa: E402
from d3p.c02_geometry import PinholeCamera, corrected_T_base_optical, project_scan  # noqa: E402
from d3p.common.config import load_config  # noqa: E402
from d3p.common.reporting import write_report  # noqa: E402

cfg = load_config(ROOT / "configs" / "pipeline.yaml")
g = cfg["geometry"]
JUMP, SIGMA, MAXLAG = 0.5, 12.0, 150
rng = np.random.default_rng(0)


def recordings(args):
    for a in args:
        kind, rest = a.split(":", 1)
        if kind == "legacy":
            for p in sorted(glob.glob(os.path.join(os.path.expanduser(rest), "rosbag2_*.npz"))):
                yield "legacy_" + os.path.basename(p)[-12:-4], from_legacy_npz(p)
        elif kind == "bag":
            name, bag, tfb, topic, s0, s1 = rest.split(":")
            yield name, extract_recording(os.path.expanduser(bag), topic, "/mecanumbot/scan", tf_bag=None if tfb == "-" else os.path.expanduser(tfb),
                                          skip_start=float(s0), skip_end=float(s1), identity_map=(tfb == "-"))


def frame_signals(f, delta=True):
    img = cv2.imdecode(np.frombuffer(f.jpg, np.uint8), cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    cam = PinholeCamera.from_fov(w, h, g["hfov_deg"], g["vfov_deg"])
    T = corrected_T_base_optical(f.T_base_optical, g["camera_delta_pitch_deg"], g["camera_delta_roll_deg"]) if delta else f.T_base_optical
    s = f.scan
    pr = project_scan(s.ranges, s.angle_min, s.angle_increment, T, cam, lidar_z_in_base=0.122, range_min=cfg["evaluation"]["min_range_m"], range_max=8.0)
    return img, gray, pr, w, h


def correlate(frames_iter):
    """Average normalised cross-correlation of J and E over frames that contain at least one range jump."""
    lags = np.arange(-MAXLAG, MAXLAG + 1)
    per = []
    for gray, pr, w in frames_iter:
        if len(pr["index"]) < 4:
            continue
        J = np.zeros(w)
        u = np.arange(w)
        n = 0
        for a in range(len(pr["index"]) - 1):
            if pr["index"][a + 1] - pr["index"][a] != 1:
                continue
            dr = abs(pr["range"][a + 1] - pr["range"][a])
            if dr < JUMP:
                continue
            mid = (pr["u"][a] + pr["u"][a + 1]) / 2
            J += min(dr, 3.0) * np.exp(-0.5 * ((u - mid) / SIGMA) ** 2)
            n += 1
        if n == 0:
            continue
        v = int(pr["v"].mean())
        gx = np.abs(gray[:, 2:] - gray[:, :-2])
        E = np.convolve(gx[max(0, v - 150):min(gray.shape[0], v + 150)].mean(axis=0), np.ones(9) / 9, mode="same")
        E = np.pad(E, (1, 1))
        Jc, Ec = J - J.mean(), E - E.mean()
        den = np.linalg.norm(Jc) * np.linalg.norm(Ec) + 1e-9
        c = np.array([np.dot(Jc[max(0, -L):w - max(0, L)], Ec[max(0, L):w - max(0, -L)]) for L in lags]) / den
        per.append(c)
    return lags, np.array(per)


def summarise(lags, per):
    if len(per) < 10:
        return {"frames_with_jumps": int(len(per)), "note": "too few frames with range jumps"}
    m = per.mean(axis=0)
    k = int(np.argmax(m))
    bg = m[np.abs(lags) > 100]
    boot = [lags[int(np.argmax(per[rng.integers(0, len(per), len(per))].mean(axis=0)))] for _ in range(200)]
    return {"frames_with_jumps": int(len(per)), "peak_lag_px": int(lags[k]), "peak_lag_px_bootstrap_sd": round(float(np.std(boot)), 1),
            "peak_corr": round(float(m[k]), 4), "background_corr_mean": round(float(bg.mean()), 4), "background_corr_sd": round(float(bg.std()), 4),
            "peak_over_background_sd": round(float((m[k] - bg.mean()) / (bg.std() + 1e-9)), 1)}


def sheet(frames, name, n):
    tiles = []
    for f in frames:
        img, gray, pr, w, h = frame_signals(f)
        vis = img.copy()
        for a, (u, v, r) in enumerate(zip(pr["u"], pr["v"], pr["range"])):
            col = (int(255 * max(0, 1 - r / 6)), 80, int(255 * min(1, r / 6)))
            cv2.circle(vis, (int(u), int(v)), 5, col, -1)
            cv2.circle(vis, (int(u), int(v)), 6, (255, 255, 255), 1)
            if a + 1 < len(pr["index"]) and pr["index"][a + 1] - pr["index"][a] == 1 and abs(pr["range"][a + 1] - r) >= JUMP:
                m = int((u + pr["u"][a + 1]) / 2)
                cv2.line(vis, (m, 0), (m, 40), (0, 255, 255), 3)
        cv2.putText(vis, f"{name} #{f.index}", (12, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
        tiles.append(cv2.resize(vis, (480, 270)))
    while len(tiles) % 4:
        tiles.append(np.zeros((270, 480, 3), np.uint8))
    out = ROOT / "reports" / "c02_overlays"
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / f"sheet_{name}.jpg"), np.vstack([np.hstack(tiles[r:r + 4]) for r in range(0, len(tiles), 4)]), [cv2.IMWRITE_JPEG_QUALITY, 88])


results = {}
for name, rec in recordings(sys.argv[1:]):
    fps = 1 / np.median(np.diff([f.t for f in rec.frames]))
    step = max(1, int(round(fps * 0.8)))                        # ~one frame per 0.8 s
    sel = rec.frames[::step]
    def gen():
        for f in sel:
            _, gray, pr, w, h = frame_signals(f)
            yield gray, pr, w
    lags, per = correlate(gen())
    results[name] = {"fps": round(float(fps), 2), "every_nth_frame": step, **summarise(lags, per)}
    vis = [f for f in sel if len(frame_signals(f)[2]["index"]) >= 8]
    if vis:
        pick = [vis[i] for i in sorted(rng.choice(len(vis), size=min(8, len(vis)), replace=False))]
        sheet(pick, name, len(pick))
    print(name, results[name], flush=True)
jp, _ = write_report("c02_evidence_alignment", results, cfg, ROOT, ROOT / "reports")
print(jp.name)
