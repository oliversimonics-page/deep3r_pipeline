"""Interactive viewer (one self-contained HTML per recording) of the FUSED map-frame cloud of the v1 chain (C7): image colours, height, owning window, time;
optional overlays: the robot path and the LiDAR scan points (slam_toolbox poses). Voxel-downsampled to <= MAX_POINTS points.
usage: c07_viewer.py <c05_dir> <windows_dir> <recordings_dir> <slam_dir> <out_dir> [--chain v1|v5] [name ...]
--chain v5: the latest chain (C11 scale selector + C12/C13 pose graph with the slice factor, production mode, all frames used); default v1 (C7)."""
import base64
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from d3p.c01_contract.extract import extract_recording  # noqa: E402
from d3p.c07_placement.chain import build_recording_cloud  # noqa: E402
from d3p.c13_posegraph import build_v5_cloud  # noqa: E402
from d3p.common.config import load_config  # noqa: E402

MAX_POINTS = 700_000
cfg = load_config(ROOT / "configs" / "pipeline.yaml")
args = sys.argv[1:]
chain = "v1"
if "--chain" in args:
    k = args.index("--chain")
    chain = args[k + 1]
    del args[k:k + 2]
c05, wdir, rdir, sdir, out = (Path(a) for a in args[:5])
names = args[5:] or sorted(p.name for p in wdir.iterdir() if p.is_dir())
d = yaml.safe_load(open(ROOT / "datasets" / "robot_20261125_camera.yaml"))["pooled"]
TEMPLATE = (Path(__file__).parent / "c07_viewer_template.html").read_text(encoding="utf-8")
b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()  # noqa: E731


def voxel_downsample(P, C, W, T, max_points):
    """Average position and colour per voxel (window id and time of the first point); grows the voxel until at most max_points remain."""
    size = 0.01
    while True:
        key = np.floor(P / size).astype(np.int64)
        _, first, inv = np.unique(key[:, 0] * 73856093 ^ key[:, 1] * 19349663 ^ key[:, 2] * 83492791, return_index=True, return_inverse=True)
        if len(first) <= max_points:
            break
        size *= 1.2
    cnt = np.bincount(inv).astype(np.float64)
    avg = lambda X: np.stack([np.bincount(inv, weights=X[:, i]) / cnt for i in range(X.shape[1])], 1)  # noqa: E731
    return avg(P), np.clip(avg(C.astype(np.float64)), 0, 255).astype(np.uint8), W[first], T[first], size


for name in names:
    meta = json.load(open(wdir / name / "windows.json"))
    rec = extract_recording(str(rdir / name / "bag"), "/mecanumbot/camera/image/compressed", "/mecanumbot/scan", tf_bag=str(sdir / ("slam_tf_" + name[-4:])), skip_start=1.0, skip_end=1.0)
    build = build_v5_cloud if chain == "v5" else build_recording_cloud
    built = build(rec, meta["windows"], c05, name, cfg, (d["camera_delta_pitch_deg"], d["camera_delta_roll_deg"]))
    P, F, UV, WID = built["points"], built["frame"], built["uv"], built["window"]
    H, W_ = np.load(c05 / name / "window_000.npz")["depth"].shape[1:]
    C = np.zeros((len(P), 3), np.uint8)
    for f in np.unique(F):
        img = cv2.cvtColor(cv2.resize(cv2.imread(str(wdir / name / f"kf_{f:05d}.jpg")), (W_, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        m = F == f
        C[m] = img[UV[m, 1], UV[m, 0]]
    t_rel = (F - F.min()) / max(F.max() - F.min(), 1)
    Pd, Cd, Wd, Td, vox = voxel_downsample(P, C, WID, t_rel, MAX_POINTS)
    centre = np.median(Pd, axis=0)
    q = np.round((Pd - centre) * 100).astype(np.int16)
    keyframes = sorted(built["owners"])
    path = np.array([[rec.frames[f].T_map_base[0, 3], rec.frames[f].T_map_base[1, 3]] for f in keyframes])
    lid = []
    for f in keyframes[::2]:
        fr = rec.frames[f]
        r = np.asarray(fr.scan.ranges, float)
        a = fr.scan.angle_min + np.arange(len(r)) * fr.scan.angle_increment
        ok = np.isfinite(r) & (r > 0.25) & (r < 8.0)
        pb = np.c_[r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok]), np.zeros(ok.sum()), np.ones(ok.sum())]
        lid.append((fr.T_map_base @ pb.T).T[:, :2])
    lid = np.concatenate(lid)
    meta_info = {"name": name, "points_full": int(len(P)), "points": int(len(Pd)), "voxel_m": round(float(vox), 3), "windows": built["windows"],
                 "centre": [float(centre[0]), float(centre[1]), float(centre[2])], "lidar_z": cfg["geometry"]["lidar_height_m"] - 0.01, "nwin": int(max(w["window"] for w in built["windows"]) + 1)}
    data = {"n": int(len(Pd)), "pos": b64(q), "col": b64(Cd), "win": b64(Wd.astype(np.uint8)), "time": b64(np.round(Td * 255).astype(np.uint8)),
            "path": b64(np.round((path - centre[:2]) * 100).astype(np.int16)), "npath": int(len(path)), "lidar": b64(np.round((lid - centre[:2]) * 100).astype(np.int16)), "nlidar": int(len(lid)), "meta": meta_info}
    html = TEMPLATE.replace("(v1)", f"({chain})").replace("__TITLE__", name).replace("__DATA__", json.dumps(data))
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}_felulet{'' if chain == 'v1' else '_' + chain}.html").write_text(html, encoding="utf-8")
    print(name, f"{len(P):,} points -> {len(Pd):,} (voxel {vox * 100:.1f} cm), {len(html) / 1e6:.1f} MB", flush=True)
