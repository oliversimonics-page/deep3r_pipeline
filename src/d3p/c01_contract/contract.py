"""C1 data contract: one canonical record per camera frame. Units: seconds, metres, radians; poses are 4x4 matrices.

Frames: T_map_base = robot base in the 2D-SLAM map (the robot is planar, z is carried through unchanged);
T_base_optical = camera optical frame in the robot base (from the TF tree, includes the neck angle).
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class CameraInfo:
    width: int
    height: int
    K: np.ndarray            # 3x3
    dist: np.ndarray         # distortion coefficients (may be empty)


@dataclass
class Scan:
    t_header: float          # header stamp (start of the sweep)
    angle_min: float
    angle_increment: float
    range_min: float
    range_max: float
    ranges: np.ndarray       # float32, NaN where the return is invalid
    time_increment: float    # seconds between beams (0 if the driver does not fill it)
    scan_time: float         # duration of one sweep (0 if not filled)

    def beam_times(self):
        """Per-beam time. Falls back to scan_time/n, then to the header time, when the driver leaves the fields empty."""
        n = len(self.ranges)
        inc = self.time_increment if self.time_increment > 0 else (self.scan_time / n if self.scan_time > 0 else 0.0)
        return self.t_header + np.arange(n) * inc

    def beam_angles(self):
        return self.angle_min + np.arange(len(self.ranges)) * self.angle_increment


@dataclass
class Frame:
    index: int
    t: float                 # image stamp
    jpg: bytes
    T_map_base: np.ndarray   # 4x4
    T_base_optical: np.ndarray  # 4x4
    scan: Scan
    scan_dt_header: float    # scan header time - image time
    scan_dt_sector: float    # time of the sweep sector inside the camera view - image time (NaN if not computable)


@dataclass
class Recording:
    frames: list
    camera: CameraInfo | None = None
    meta: dict = field(default_factory=dict)
