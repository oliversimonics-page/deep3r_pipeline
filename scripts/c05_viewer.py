"""Interactive point-cloud viewer (one self-contained HTML per recording) of the VGGT-Omega windows, in MODEL units (no metric scale applied).
Every window lives in its own coordinate frame (the model's), so windows are shown one at a time.
usage: c05_viewer.py <c05_dir> <windows_dir> <out_dir> <name> [<name> ...]"""
import base64
import json
import sys
from pathlib import Path

import cv2
import numpy as np

N_PTS = 60000
CONF_Q = 0.30


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def window_data(npz, meta_w, jpg_dir, rng):
    w = np.load(npz)
    S, H, W = w["depth"].shape
    K, c2w, conf, depth = w["K"], w["c2w"], w["conf"].astype(np.float32), w["depth"].astype(np.float32)
    v, u = np.mgrid[0:H, 0:W]
    pix = np.stack([u, v, np.ones_like(u)], -1).reshape(-1, 3).astype(np.float64)
    pts, cols, dep = [], [], []
    ok_all = np.isfinite(depth) & (depth > 0)
    thr_c = np.quantile(conf[ok_all], CONF_Q)
    thr_d = np.quantile(depth[ok_all], 0.99)
    for k in range(S):
        d = depth[k].reshape(-1)
        ok = (np.isfinite(d) & (d > 0) & (d < thr_d) & (conf[k].reshape(-1) >= thr_c))
        idx = np.flatnonzero(ok)
        if len(idx) > N_PTS // S:
            idx = rng.choice(idx, N_PTS // S, replace=False)
        cam = (pix[idx] @ np.linalg.inv(K[k]).T) * d[idx, None]
        world = (c2w[k] @ np.c_[cam, np.ones(len(idx))].T).T[:, :3]
        img = cv2.imread(str(jpg_dir / f"kf_{meta_w['frame_indices'][k]:05d}.jpg"))
        img = cv2.cvtColor(cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).reshape(-1, 3)
        pts.append(world)
        cols.append(img[idx])
        dep.append(d[idx])
    pts, cols, dep = np.concatenate(pts), np.concatenate(cols), np.concatenate(dep)
    pts[:, 1] *= -1                                          # OpenCV y points down; the viewer's y is up
    centres = c2w[:, :3, 3] * [1, -1, 1]
    centre = np.median(pts, axis=0)
    scale = float(np.percentile(np.linalg.norm(pts - centre, axis=1), 98)) or 1.0
    norm = lambda p: (p - centre) / scale                    # noqa: E731
    # camera path and small frustums as line segments, in normalised coordinates
    segs = []
    cn = norm(centres)
    for a, b in zip(cn[:-1], cn[1:]):
        segs += [a, b]
    f = 0.06
    for k in range(S):
        R = c2w[k, :3, :3] * np.array([[1], [-1], [1]])
        o = cn[k]
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            tip = o + (R @ np.array([sx * 0.6, sy * 0.35, 1.0])) * f
            segs += [o, tip]
        corners = [o + (R @ np.array([sx * 0.6, sy * 0.35, 1.0])) * f for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        for a, b in zip(corners, corners[1:] + corners[:1]):
            segs += [a, b]
    q = np.round(np.clip(norm(pts), -1.5, 1.5) / 1.5 * 32767).astype(np.int16)
    spread = float(np.max(np.linalg.norm(centres[:, None] - centres[None], axis=2)))
    return {"n": len(pts), "pts": b64(q), "cols": b64(cols.astype(np.uint8)), "depth": b64(np.round(255 * np.clip(dep / thr_d, 0, 1)).astype(np.uint8)),
            "lines": b64(np.array(segs, np.float32)), "nlines": len(segs), "scale": scale, "frames": [int(meta_w["frame_indices"][0]), int(meta_w["frame_indices"][-1])],
            "t": [round(meta_w["t1"] - meta_w["t0"], 1)], "spread_model_units": round(spread, 3), "pose_scale_valid": meta_w["pose_scale_valid"], "tail": meta_w["aligned_tail"]}


TEMPLATE = (Path(__file__).parent / "c05_viewer_template.html").read_text(encoding="utf-8")

if __name__ == "__main__":
    c05, wdir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[4:]:
        meta = json.load(open(wdir / name / "windows.json"))
        rng = np.random.default_rng(0)
        data = [window_data(c05 / name / f"window_{w['window']:03d}.npz", w, wdir / name, rng) for w in meta["windows"]]
        html = TEMPLATE.replace("__TITLE__", name).replace("__DATA__", json.dumps(data))
        (out / f"{name}.html").write_text(html, encoding="utf-8")
        print(name, len(data), "windows", f"{len(html) / 1e6:.1f} MB")
