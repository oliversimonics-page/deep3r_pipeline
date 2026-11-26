"""C10 baseline 4, GPU part: Depth Anything V2 (relative disparity) on every keyframe of the windows of a recording; saves <out>/<name>.npz with frame_indices and pred (N, 360, 640) float16.
usage: c10_da_run.py <windows_dir> <out_dir> <hf_model_id> <recording> ..."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

wdir, out, model_id = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
out.mkdir(parents=True, exist_ok=True)
dev = "cuda"
proc = AutoImageProcessor.from_pretrained(model_id)
model = AutoModelForDepthEstimation.from_pretrained(model_id).to(dev).eval()
for name in sys.argv[4:]:
    meta = json.load(open(wdir / name / "windows.json"))
    frames = sorted({f for w in meta["windows"] for f in w["frame_indices"]})
    preds = []
    for i in range(0, len(frames), 8):
        imgs = [Image.open(wdir / name / f"kf_{f:05d}.jpg").convert("RGB") for f in frames[i:i + 8]]
        inp = proc(images=imgs, return_tensors="pt").to(dev)
        with torch.no_grad():
            d = model(**inp).predicted_depth.unsqueeze(1)
        d = torch.nn.functional.interpolate(d, size=(360, 640), mode="bilinear", align_corners=False)[:, 0]
        preds.append(d.float().cpu().numpy().astype(np.float16))
        print(name, i + len(imgs), "/", len(frames), flush=True)
    np.savez_compressed(out / f"{name}.npz", frame_indices=np.array(frames), pred=np.concatenate(preds))
print("done", model_id)
