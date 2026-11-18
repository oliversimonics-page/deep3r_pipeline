"""C2 pinhole camera with optional radial distortion. Optical frame: x right, y down, z forward. Pixel coordinates are continuous with the
principal point at the image centre (w/2, h/2) unless a calibration says otherwise."""

import numpy as np


class PinholeCamera:
    def __init__(self, width, height, fx, fy, cx=None, cy=None, k1=0.0, k2=0.0):
        self.width, self.height = int(width), int(height)
        self.fx, self.fy = float(fx), float(fy)
        self.cx = self.width / 2 if cx is None else float(cx)
        self.cy = self.height / 2 if cy is None else float(cy)
        self.k1, self.k2 = float(k1), float(k2)

    @classmethod
    def from_fov(cls, width, height, hfov_deg, vfov_deg):
        return cls(width, height, (width / 2) / np.tan(np.deg2rad(hfov_deg) / 2), (height / 2) / np.tan(np.deg2rad(vfov_deg) / 2))

    @property
    def K(self):
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    def hfov_deg(self):
        return float(np.rad2deg(2 * np.arctan((self.width / 2) / self.fx)))

    def vfov_deg(self):
        return float(np.rad2deg(2 * np.arctan((self.height / 2) / self.fy)))

    def project(self, pts, min_depth=0.05):
        """pts: (n, 3) in the optical frame -> (u, v, ok). ok: in front of the camera and inside the image."""
        pts = np.asarray(pts, float).reshape(-1, 3)
        z = pts[:, 2]
        front = z > min_depth
        zs = np.where(front, z, 1.0)
        x, y = pts[:, 0] / zs, pts[:, 1] / zs
        r2 = x * x + y * y
        d = 1.0 + self.k1 * r2 + self.k2 * r2 * r2
        u, v = self.fx * x * d + self.cx, self.fy * y * d + self.cy
        ok = front & (u >= 0) & (u < self.width) & (v >= 0) & (v < self.height)
        return u, v, ok

    def unproject(self, u, v, depth, iters=30):
        """Pixels + z-depth -> points in the optical frame (inverts the radial distortion by fixed-point iteration)."""
        u, v, depth = (np.asarray(a, float) for a in (u, v, depth))
        xd, yd = (u - self.cx) / self.fx, (v - self.cy) / self.fy
        x, y = xd.copy(), yd.copy()
        for _ in range(iters):
            r2 = x * x + y * y
            d = 1.0 + self.k1 * r2 + self.k2 * r2 * r2
            x, y = xd / d, yd / d
        return np.stack([x * depth, y * depth, depth], axis=-1)
