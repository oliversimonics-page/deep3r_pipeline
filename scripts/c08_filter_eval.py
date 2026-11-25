"""How well do the C8 filters separate good LiDAR/depth pairs from wrong ones?  Proxy for "good": the pair's ratio agrees with the scale of its window (+-TOL), because a pair
taken from the wrong surface (furniture seat instead of the far wall, a hole in the depth map) deviates from it. Candidate rules are compared by precision (good share of the
kept pairs) and recall (share of all good candidates kept). Also writes a 4-colour overlay sheet to check the proxy by eye.
usage: c08_filter_eval.py <c05_dir> <windows_dir> <recordings_dir> <sheet.jpg>"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from d3p.c01_contract.extract import extract_recording  # noqa: E402
from d3p.c02_geometry import corrected_T_base_optical  # noqa: E402
from d3p.c08_stripe import depth_edge_mask, view_pairs  # noqa: E402
from d3p.c09_stripe_scale import stripe_scale  # noqa: E402
from d3p.common.config import load_config  # noqa: E402
from d3p.common.reporting import write_report  # noqa: E402

TOL = 0.10
cfg = load_config(ROOT / "configs" / "pipeline.yaml")
p, g = cfg["stripe"], cfg["geometry"]
c05, wdir, rdir, sheet = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
d = yaml.safe_load(open(ROOT / "datasets" / "robot_20261125_camera.yaml"))["pooled"]
dp, dr = d["camera_delta_pitch_deg"], d["camera_delta_roll_deg"]
LZ = g["lidar_height_m"] - 0.01
cols = {k: [] for k in ("good", "conf_rank", "edge", "patch", "range", "kept", "win", "ratio", "z")}
sheet_views = []

for name in sorted(p_.name for p_ in wdir.iterdir() if p_.is_dir()):
    meta = json.load(open(wdir / name / "windows.json"))
    rec = extract_recording(str(rdir / name / "bag"), "/mecanumbot/camera/image/compressed", "/mecanumbot/scan", skip_start=1.0, skip_end=1.0, identity_map=True)
    for w in meta["windows"]:
        z = np.load(c05 / name / f"window_{w['window']:03d}.npz")
        dep, conf, K = z["depth"].astype(np.float32), z["conf"].astype(np.float32), z["K"]
        ok = np.isfinite(dep) & (dep > 0)
        cvals = np.sort(conf[ok])
        thr = float(np.quantile(conf[ok], p["conf_quantile"]))
        views = []
        for k, fi in enumerate(w["frame_indices"]):
            fr = rec.frames[fi]
            T = corrected_T_base_optical(fr.T_base_optical, dp, dr)
            em = depth_edge_mask(dep[k], p["edge_rel_grad"], p["edge_dilate_px"])
            views.append((fr, T, view_pairs(fr.scan.ranges, fr.scan.angle_min, fr.scan.angle_increment, T, dep[k], conf[k], K[k], LZ, p, thr, em), k))
        est = stripe_scale([v[2] for v in views], p)
        s_ref = est["s_B_unvalidated"]
        if s_ref is None:
            continue
        for fr, T, pr, k in views:
            c = pr["cand"]
            if len(c["beam"]) == 0:
                continue
            good = np.abs(c["ratio"] / s_ref - 1) <= TOL
            cols["good"] += list(good)
            cols["conf_rank"] += list(np.searchsorted(cvals, c["conf"]) / len(cvals))
            cols["edge"] += list(c["edge"])
            cols["patch"] += list(c["patch"])
            cols["range"] += list(c["range_m"])
            cols["kept"] += list(c["kept"])
            cols["win"] += [hash((name, w["window"])) % 100000] * len(good)
            cols["ratio"] += list(c["ratio"] / s_ref)
            cols["z"] += list(c["z_lidar"])
            sheet_views.append((name, w["window"], w["frame_indices"][k], fr, c, good, dep[k]))
    print(name, "done", flush=True)

A = {k: np.array(v) for k, v in cols.items()}
good, kept = A["good"].astype(bool), A["kept"].astype(bool)
n = len(good)


def rule_stats(mask):
    """mask: True = keep."""
    return {"kept": int(mask.sum()), "precision": round(float(good[mask].mean()), 3) if mask.any() else None, "recall": round(float((good & mask).sum() / good.sum()), 3),
            "wrong_kept_share_of_all_wrong": round(float(((~good) & mask).sum() / max((~good).sum(), 1)), 3)}


res = {"tolerance_for_good": TOL, "candidates_with_valid_depth": int(n), "good_share_among_all_candidates": round(float(good.mean()), 3), "current_rule": rule_stats(kept), "rules": {}}
rules = {"no filter": np.ones(n, bool), "edge only": ~A["edge"].astype(bool)}
for q in (0.05, 0.10, 0.20, 0.30, 0.40):
    rules[f"confidence rank >= {q}"] = A["conf_rank"] >= q
for t in (0.02, 0.05, 0.10, 0.20, 0.40):
    rules[f"patch spread <= {t}"] = A["patch"] <= t
for rmax in (3.0, 4.0, 5.0):
    rules[f"range <= {rmax} m"] = A["range"] <= rmax
rules["conf>=0.10 & no edge (current)"] = (A["conf_rank"] >= 0.10) & ~A["edge"].astype(bool)
rules["conf>=0.10 & patch<=0.10"] = (A["conf_rank"] >= 0.10) & (A["patch"] <= 0.10)
rules["no edge & patch<=0.10"] = ~A["edge"].astype(bool) & (A["patch"] <= 0.10)
rules["conf>=0.10 & no edge & patch<=0.10"] = (A["conf_rank"] >= 0.10) & ~A["edge"].astype(bool) & (A["patch"] <= 0.10)
rules["conf>=0.10 & patch<=0.05"] = (A["conf_rank"] >= 0.10) & (A["patch"] <= 0.05)
for k, m in rules.items():
    res["rules"][k] = rule_stats(m)
res["good_share_by_group"] = {"rejected_by_confidence_10": round(float(good[A["conf_rank"] < 0.10].mean()), 3), "edge_pixels": round(float(good[A["edge"].astype(bool)].mean()), 3),
                              "non_edge_pixels": round(float(good[~A["edge"].astype(bool)].mean()), 3)}
for lo, hi in ((0.25, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 5.0), (5.0, 8.0)):
    m = (A["range"] >= lo) & (A["range"] < hi)
    res["good_share_by_group"][f"range {lo}-{hi} m"] = {"n": int(m.sum()), "good": round(float(good[m].mean()), 3)}
for k, r_ in res["rules"].items():
    print("%-40s kept %6d precision %s recall %s wrong-kept-share %s" % (k, r_["kept"], r_["precision"], r_["recall"], r_["wrong_kept_share_of_all_wrong"]))
print("current:", res["current_rule"], "| good share overall", res["good_share_among_all_candidates"], "|", res["good_share_by_group"], flush=True)

rng = np.random.default_rng(1)
tiles = []
for i in sorted(rng.choice(len(sheet_views), 20, replace=False)):
    name, wi, fi, fr, c, gd, dep = sheet_views[i]
    img = cv2.imdecode(np.frombuffer(fr.jpg, np.uint8), cv2.IMREAD_COLOR)
    sx, sy = img.shape[1] / dep.shape[1], img.shape[0] / dep.shape[0]
    for u, v, kp, gg in zip(c["u"], c["v"], c["kept"], gd):
        col = (0, 220, 0) if (kp and gg) else (0, 0, 255) if kp else (255, 200, 0) if gg else (150, 150, 150)       # BGR: green kept+good, red kept+wrong, cyan rejected+good, gray rejected+wrong
        cv2.circle(img, (int(u * sx), int(v * sy)), 8, col, -1)
    cv2.putText(img, f"{name[-4:]} w{wi} #{fi}  kept {int(c['kept'].sum())}/{len(c['kept'])}", (14, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 4)
    tiles.append(cv2.resize(img, (480, 270)))
sheet.parent.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(sheet), np.vstack([np.hstack(tiles[r:r + 4]) for r in range(0, 20, 4)]), [cv2.IMWRITE_JPEG_QUALITY, 88])
print(write_report("c08_filter_eval", res, cfg, ROOT, ROOT / "reports")[0].name)
