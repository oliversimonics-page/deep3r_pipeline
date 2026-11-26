"""C10 baseline 5, GPU part: MapAnything on the windows with five input sets: img | img+K | img+K+poses | img+K+stripe | img+K+poses+stripe (K = calibrated centred pinhole, poses = slam x camera extrinsic
in the map frame, stripe = sparse LiDAR depth of the input sectors). Saves <out>/<recording>/window_NNN.npz with, per variant, depth_z, c2w, conf (float16) and the model's own intrinsics K of the output.
usage: c10_ma_run.py <windows_dir> <inputs_dir> <out_dir> <hf_model_id> <recording> ..."""
import copy
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from mapanything.models import MapAnything
from mapanything.utils.image import preprocess_inputs

W, H = 518, 294
wdir, idir, out, model_id = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
model = MapAnything.from_pretrained(model_id).to("cuda").eval()
VARIANTS = {"img": (False, False, False), "img_K": (True, False, False), "img_K_pose": (True, True, False), "img_K_stripe": (True, False, True), "img_K_pose_stripe": (True, True, True)}


def run(views):
    with torch.no_grad():
        o = model.infer(copy.deepcopy(views), memory_efficient_inference=True, use_amp=True, amp_dtype="bf16", apply_mask=False, mask_edges=False, apply_confidence_mask=False)
    return {"depth_z": np.stack([x["depth_z"][0, ..., 0].float().cpu().numpy() for x in o]).astype(np.float16),
            "c2w": np.stack([x["camera_poses"][0].float().cpu().numpy() for x in o]),
            "conf": np.stack([x["conf"][0].float().cpu().numpy() for x in o]).astype(np.float16),
            "K": np.stack([x["intrinsics"][0].float().cpu().numpy() for x in o])}


for name in sys.argv[5:]:
    (out / name).mkdir(parents=True, exist_ok=True)
    for f in sorted((idir / name).glob("window_*.npz")):
        z = np.load(f)
        imgs = [np.asarray(Image.open(wdir / name / f"kf_{i:05d}.jpg").convert("RGB").resize((W, H), Image.BILINEAR)) for i in z["frame_indices"]]
        res = {}
        for vn, (use_k, use_pose, use_stripe) in VARIANTS.items():
            views = []
            for k, im in enumerate(imgs):
                v = {"img": im}
                if use_k:
                    v["intrinsics"] = z["K"].astype(np.float32)
                if use_pose:
                    v["camera_poses"] = z["T_map_cam"][k].astype(np.float32)
                    v["is_metric_scale"] = torch.tensor([True])
                if use_stripe:
                    v["depth_z"] = z["sparse"][k].astype(np.float32)
                    v["is_metric_scale"] = torch.tensor([True])
                views.append(v)
            views = preprocess_inputs(views, resize_mode="fixed_size", size=(W, H), verbose=False)
            for key, val in run(views).items():
                res[f"{vn}__{key}"] = val
        np.savez_compressed(out / name / f.name, frame_indices=z["frame_indices"], **res)
        print(name, f.name, "done", flush=True)
print("finished", model_id)
