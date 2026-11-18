"""Read the .npz files of the 2026-11 experiments (keys t, jpg, base, t_bo, scan_r, scan_b, scan_dt) into the contract."""

import numpy as np

from ..common import se3
from .contract import Frame, Recording, Scan


def from_legacy_npz(path, name=None):
    npz = np.load(path, allow_pickle=True)
    d = {k: npz[k] for k in ("t", "jpg", "base", "t_bo", "scan_r", "scan_b", "scan_dt")}   # read each array once (indexing an npz re-reads it every time)
    n = len(d["t"])
    frames = []
    for i in range(n):
        x, y, z, yaw = (float(v) for v in d["base"][i])
        T_map_base = se3.make(se3.quat_to_mat(0, 0, np.sin(yaw / 2), np.cos(yaw / 2)), [x, y, z])
        bearings = np.asarray(d["scan_b"][i], float)
        ranges = np.asarray(d["scan_r"][i], np.float32)
        inc = float(np.median(np.diff(bearings))) if len(bearings) > 1 else 0.0
        dt = float(d["scan_dt"][i])
        scan = Scan(t_header=float(d["t"][i]) + dt, angle_min=float(bearings[0]), angle_increment=inc,
                    range_min=0.0, range_max=float(np.nanmax(ranges)) if np.isfinite(ranges).any() else 1.0,
                    ranges=ranges, time_increment=0.0, scan_time=0.0)
        frames.append(Frame(index=i, t=float(d["t"][i]), jpg=bytes(np.asarray(d["jpg"][i], np.uint8)),
                            T_map_base=T_map_base, T_base_optical=np.asarray(d["t_bo"][i], float), scan=scan,
                            scan_dt_header=dt, scan_dt_sector=float("nan")))
    return Recording(frames=frames, meta={"source": str(path), "format": "legacy-npz", "name": name})
