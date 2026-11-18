"""Measure delivered MJPG fps and image brightness at several manual exposures, using the same GStreamer source as the capture node.
Usage on the robot (ROS not needed):  python3 exposure_sweep.py /dev/video0 1280 720 30 [exposures_100us ...]   -> JSON on stdout"""

import json
import sys
import time

import numpy as np

import v4l2util as v

dev, w, h, fps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
exposures = [int(x) for x in sys.argv[5:]] or [50, 100, 150, 200, 250, 300]
res = []
for exp in exposures:
    rb = v.set_manual_exposure(dev, exp)
    frames = []
    pipe, loop = v.start_jpeg_source(dev, w, h, fps, lambda data, cap_ns, arr_ns: frames.append((data, cap_ns, arr_ns)))
    time.sleep(1.5)
    frames.clear()
    time.sleep(4.0)
    pipe.set_state(__import__("gi.repository.Gst", fromlist=["Gst"]).State.NULL)
    loop.quit()
    n = len(frames)
    caps = np.array([f[1] for f in frames], float) * 1e-9
    gaps = np.diff(caps) if n > 1 else np.array([np.nan])
    import cv2
    means = [float(cv2.imdecode(np.frombuffer(f[0], np.uint8), cv2.IMREAD_GRAYSCALE).mean()) for f in frames[::15]]
    lat = [(f[2] - f[1]) * 1e-6 for f in frames]
    res.append({"exposure_100us": exp, "exposure_ms": exp / 10, "readback": rb, "frames": n,
                "fps": round((n - 1) / (caps[-1] - caps[0]), 2) if n > 1 else None,
                "gap_ms_median": round(float(np.median(gaps)) * 1000, 1), "gap_ms_max": round(float(np.max(gaps)) * 1000, 1),
                "mean_gray": round(float(np.mean(means)), 1) if means else None, "jpeg_kb_median": round(float(np.median([len(f[0]) for f in frames])) / 1024, 1),
                "arrival_minus_capture_ms_median": round(float(np.median(lat)), 1)})
    time.sleep(0.5)
print(json.dumps(res, indent=1))
