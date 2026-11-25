"""C5 step 2 (GPU node, the cut3r venv + vggt-omega on PYTHONPATH + deep3r_pipeline/src): VGGT-Omega on every window of the prepared recordings.
usage: c05_run_windows.py <prepared_dir> <out_dir> <weights.pt> <name> [<name> ...]
Per window one npz (contract of d3p.c05_vggt_omega); per recording a timing/memory log. fp16 autocast with autocast=False in the model (Turing: bf16 is
emulated). Attention is restricted to the memory-efficient and flash kernels, so a silent fall-back to the O(N^2) math kernel raises instead.
The first window of every recording is run twice (reproducibility)."""
import json
import os
import sys
import time

import numpy as np
import torch

from d3p.c05_vggt_omega import compare_windows, pack_window, validate_window
from vggt_omega.models import VGGTOmega
from vggt_omega.utils.load_fn import load_and_preprocess_images
from vggt_omega.utils.pose_enc import encoding_to_camera

prep, out, weights, names = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
dev = torch.device("cuda")
print("gpu:", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0), flush=True)
t0 = time.time()
model = VGGTOmega(autocast=False)
model.load_state_dict(torch.load(weights, map_location="cpu"))
model = model.to(dev).eval()
print(f"model loaded in {time.time() - t0:.0f} s", flush=True)

import contextlib
try:
    from torch.nn.attention import SDPBackend, sdpa_kernel

    def kernels():
        return sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION])      # a fresh context manager per call: they are single-use
    no_math = True
except Exception as e:                                   # older torch: cannot exclude the math kernel; reported in the log
    print("WARNING: cannot restrict the attention kernels:", e, flush=True)

    def kernels():
        return contextlib.nullcontext()
    no_math = False


def run(frame_paths, indices):
    imgs = load_and_preprocess_images(frame_paths, image_resolution=512).to(dev)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t = time.time()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16), kernels():
        pred = model(imgs)
    extr, intr = encoding_to_camera(pred["pose_enc"], pred["images"].shape[-2:])
    torch.cuda.synchronize()
    ms = (time.time() - t) * 1000
    peak = torch.cuda.max_memory_allocated() / 2 ** 30
    w = pack_window(indices, extr.float().squeeze(0).cpu().numpy(), intr.float().squeeze(0).cpu().numpy(),
                    pred["depth"].float().squeeze(0).cpu().numpy(), pred["depth_conf"].float().squeeze(0).cpu().numpy(), ms, peak)
    del pred, imgs
    torch.cuda.empty_cache()
    return w


summary = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "math_kernel_excluded": no_math, "recordings": {}}
for name in names:
    meta = json.load(open(os.path.join(prep, name, "windows.json")))
    od = os.path.join(out, name)
    os.makedirs(od, exist_ok=True)
    log = []
    for w in meta["windows"]:
        paths = [os.path.join(prep, name, f"kf_{i:05d}.jpg") for i in w["frame_indices"]]
        res = run(paths, w["frame_indices"])
        problems = validate_window(res)
        entry = {"window": w["window"], "ms": round(res["ms"]), "peak_mem_gb": round(res["peak_mem_gb"], 2), "problems": problems,
                 "fov_deg_median": [round(float(x), 2) for x in np.median(res["fov_deg"], axis=0)]}
        if w["window"] == 0:
            again = run(paths, w["frame_indices"])
            entry["repeat"] = compare_windows(res, again)
        log.append(entry)
        np.savez_compressed(os.path.join(od, f"window_{w['window']:03d}.npz"), **res)
        print(name, entry, flush=True)
    summary["recordings"][name] = log
json.dump(summary, open(os.path.join(out, "c05_summary.json"), "w"), indent=1)
print("DONE", f"{time.time() - t0:.0f} s total", flush=True)
