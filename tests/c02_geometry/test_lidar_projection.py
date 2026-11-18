import numpy as np

from d3p.common import se3
from d3p.c02_geometry import PinholeCamera, project_scan
from d3p.c01_contract.synth_bag import OPTICAL

CAM = PinholeCamera(1280, 720, 1450.0, 1449.0)
LZ, CX, H, XWALL = 0.122, 0.05, 0.098, 3.5          # scan plane height in base, camera x in base, camera above the plane, wall distance (x forward)


def level_camera(extra=np.eye(3)):
    return se3.make(OPTICAL @ extra, [CX, 0.0, LZ + H])


def wall_scan(n=201):
    ang = np.linspace(-np.pi, np.pi, n, endpoint=False)
    r = np.full(n, np.inf)
    fwd = np.cos(ang) > 0.05
    r[fwd] = XWALL / np.cos(ang[fwd])
    r[~fwd] = np.nan
    return r, -np.pi, 2 * np.pi / n


def test_level_camera_matches_the_analytic_projection_to_1e_9_pixels():
    r, a0, inc = wall_scan()
    out = project_scan(r, a0, inc, level_camera(), CAM, lidar_z_in_base=LZ)
    az = out["bearing"]
    zc = XWALL - CX
    assert len(az) > 20
    assert np.abs(out["u"] - (640 + 1450.0 * (-XWALL * np.tan(az)) / zc)).max() < 1e-9
    assert np.abs(out["v"] - (360 + 1449.0 * H / zc)).max() < 1e-9          # v = c_y + f*h/Z : every wall hit on one row
    assert np.allclose(out["depth"], zc)


def test_pitch_up_moves_the_stripe_down_by_f_tan_of_the_sum():
    r, a0, inc = wall_scan()
    for deg in (-5.0, 5.0, 10.0):
        th = np.deg2rad(deg)
        # camera pitched up by th about its own x axis (rot_x(+th) tips the view up)
        out = project_scan(r, a0, inc, level_camera(np.array([[1, 0, 0], [0, np.cos(th), -np.sin(th)], [0, np.sin(th), np.cos(th)]])), CAM, lidar_z_in_base=LZ)
        zc = XWALL - CX
        i0 = np.argmin(np.abs(out["bearing"]))                          # the beam straight ahead (x = 0 in the image)
        expect_v = 360 + 1449.0 * np.tan(np.arctan(H / zc) + th)
        assert abs(out["v"][i0] - expect_v) < 1e-6, deg


def test_the_stripe_leaves_the_image_when_the_camera_looks_up_about_12_degrees():
    # camera 9.8 cm above the plane, wall at 3.45 m: v = 360 + f*tan(atan(h/Z) + pitch) reaches the bottom edge (720) at ~12.3 deg
    r, a0, inc = wall_scan()
    def tilt(deg):
        th = np.deg2rad(deg)
        return level_camera(np.array([[1, 0, 0], [0, np.cos(th), -np.sin(th)], [0, np.sin(th), np.cos(th)]]))
    assert len(project_scan(r, a0, inc, tilt(11.5), CAM, lidar_z_in_base=LZ)["index"]) > 0
    assert len(project_scan(r, a0, inc, tilt(13.0), CAM, lidar_z_in_base=LZ)["index"]) == 0      # "neck 550" (~13 deg up): the scan plane is outside the image


def test_invalid_and_out_of_range_returns_are_dropped_and_indices_map_back():
    r, a0, inc = wall_scan()
    full = project_scan(r, a0, inc, level_camera(), CAM, lidar_z_in_base=LZ)
    r2 = r.copy()
    r2[full["index"][3]] = np.nan                                       # a dropout
    clipped = project_scan(r2, a0, inc, level_camera(), CAM, lidar_z_in_base=LZ, range_max=3.6)
    assert full["index"][3] not in clipped["index"]
    assert (clipped["range"] <= 3.6).all() and len(clipped["index"]) < len(full["index"])
    assert np.allclose(r[full["index"]], full["range"])                 # index -> original beam


def test_returns_behind_the_camera_are_not_projected():
    n = 201
    ang = np.linspace(-np.pi, np.pi, n, endpoint=False)
    r = np.full(n, 2.0)
    out = project_scan(r, -np.pi, 2 * np.pi / n, level_camera(), CAM, lidar_z_in_base=LZ)
    assert np.all(np.cos(out["bearing"]) > 0)                            # only the forward half can be in front of the camera
    assert len(out["index"]) < n // 2


def test_a_higher_camera_pushes_the_stripe_lower_in_the_image_and_a_farther_wall_pulls_it_up():
    r, a0, inc = wall_scan()
    near = project_scan(r, a0, inc, level_camera(), CAM, lidar_z_in_base=LZ)
    higher = project_scan(r, a0, inc, se3.make(OPTICAL, [CX, 0, LZ + 2 * H]), CAM, lidar_z_in_base=LZ)
    far = project_scan(r * 2, a0, inc, level_camera(), CAM, lidar_z_in_base=LZ)
    assert higher["v"].mean() > near["v"].mean() > far["v"].mean() > 360
