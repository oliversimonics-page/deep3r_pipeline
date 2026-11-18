"""C2: where the 2D LiDAR returns land in the camera image.

The LDS-02 frame is mounted without rotation, 0.122 m above base_link (URDF base_scan); base_link is 0.01 m above the floor, so the scan plane is
0.132 m above the floor. A return at range r and bearing a is p_base = (x0 + r cos a, y0 + r sin a, z_lidar)."""

import numpy as np

from ..common import se3


def project_scan(ranges, angle_min, angle_increment, T_base_optical, camera, lidar_z_in_base=0.122, lidar_xy_in_base=(0.0, 0.0),
                 range_min=0.0, range_max=np.inf, min_depth=0.05):
    """Project the valid returns into the image. Returns a dict of equal-length arrays (only returns inside the image and in front of the camera):
    index (beam), u, v, range, depth (z in the optical frame), bearing."""
    r = np.asarray(ranges, float)
    ang = angle_min + np.arange(len(r)) * angle_increment
    good = np.isfinite(r) & (r >= range_min) & (r <= range_max)
    idx = np.flatnonzero(good)
    r, ang = r[idx], ang[idx]
    p_base = np.stack([lidar_xy_in_base[0] + r * np.cos(ang), lidar_xy_in_base[1] + r * np.sin(ang), np.full(len(r), lidar_z_in_base)], axis=1)
    p_opt = (se3.inv(np.asarray(T_base_optical, float)) @ np.vstack([p_base.T, np.ones(len(r))]))[:3].T
    u, v, ok = camera.project(p_opt, min_depth=min_depth)
    return {"index": idx[ok], "u": u[ok], "v": v[ok], "range": r[ok], "depth": p_opt[ok, 2], "bearing": ang[ok]}
