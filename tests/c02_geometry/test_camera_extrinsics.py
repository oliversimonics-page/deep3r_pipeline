import numpy as np
import pytest

from d3p.common import se3
from d3p.c02_geometry import PinholeCamera, camera_delta, camera_pitch_roll, corrected_T_base_optical, rot_x, rot_z
from d3p.c01_contract.synth_bag import OPTICAL


def test_from_fov_returns_the_same_fov():
    cam = PinholeCamera.from_fov(1280, 720, 47.7, 27.9)
    assert abs(cam.hfov_deg() - 47.7) < 1e-9 and abs(cam.vfov_deg() - 27.9) < 1e-9
    assert abs(cam.fx - 1448.4) < 1.0 and abs(cam.fy - 1449.1) < 1.0          # the f = 1450 px used throughout the explainer pages


def test_optical_axis_hits_the_principal_point_and_a_known_point_is_exact():
    cam = PinholeCamera(1280, 720, 1450.0, 1448.0)
    u, v, ok = cam.project([[0, 0, 3.0], [0.8, 0.4, 2.0]])
    assert np.allclose([u[0], v[0]], [640, 360]) and ok.all()
    assert np.isclose(u[1], 640 + 1450 * 0.4, atol=1e-9) and np.isclose(v[1], 360 + 1448 * 0.2, atol=1e-9)


def test_points_behind_or_outside_are_not_ok():
    cam = PinholeCamera(1280, 720, 1450.0, 1450.0)
    _, _, ok = cam.project([[0, 0, -1.0], [0, 0, 0.01], [10.0, 0, 1.0], [0, 5.0, 1.0], [0, 0, 2.0]])
    assert ok.tolist() == [False, False, False, False, True]


def test_project_unproject_roundtrip_with_and_without_distortion():
    r = np.random.default_rng(1)
    for k1, k2 in [(0.0, 0.0), (-0.08, 0.01), (0.05, -0.02)]:
        cam = PinholeCamera(1280, 720, 1450.0, 1449.0, 641.5, 359.0, k1, k2)
        pts = np.stack([r.uniform(-1.0, 1.0, 400), r.uniform(-0.5, 0.5, 400), r.uniform(1.0, 6.0, 400)], 1)
        u, v, ok = cam.project(pts)
        back = cam.unproject(u[ok], v[ok], pts[ok, 2])
        assert ok.sum() > 100 and np.abs(back - pts[ok]).max() < 1e-9


def test_rotations_are_orthonormal_and_rot_x_tips_the_view_up():
    for R in (rot_x(0.3), rot_z(-0.7)):
        assert np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1)
    a = np.deg2rad(6.57)
    fwd_base = OPTICAL @ rot_x(a) @ np.array([0, 0, 1.0])          # robot base: x forward, z up
    assert np.isclose(fwd_base[2], np.sin(a)) and np.isclose(fwd_base[0], np.cos(a))


def test_camera_delta_gives_exactly_the_stated_pitch_and_the_projected_roll():
    p, r = np.deg2rad(6.57), np.deg2rad(-3.06)
    R = OPTICAL @ camera_delta(OPTICAL, p, r)
    pitch, roll = camera_pitch_roll(R)
    assert np.isclose(pitch, p, atol=1e-12)
    assert np.isclose(roll, np.arcsin(np.sin(r) * np.cos(p)), atol=1e-12)      # roll seen after the pitch: slightly smaller than r (3.04 vs 3.06 deg)
    assert camera_pitch_roll(OPTICAL) == (0.0, 0.0)


def test_yaw_in_the_delta_turns_the_view_about_the_base_vertical_without_changing_pitch():
    R0 = OPTICAL @ camera_delta(OPTICAL, np.deg2rad(5), 0.0)
    Ry = OPTICAL @ camera_delta(OPTICAL, np.deg2rad(5), 0.0, yaw=np.deg2rad(10))
    f0, fy_ = R0 @ [0, 0, 1.0], Ry @ [0, 0, 1.0]
    assert np.isclose(f0[2], fy_[2])
    assert np.isclose(np.arctan2(fy_[1], fy_[0]) - np.arctan2(f0[1], f0[0]), np.deg2rad(10))


def test_corrected_extrinsic_keeps_translation_and_stays_rigid():
    T = se3.make(OPTICAL, [0.05, 0.0, 0.23])
    C = corrected_T_base_optical(T, 6.57, -3.06)
    assert np.allclose(C[:3, 3], T[:3, 3]) and np.allclose(C[:3, :3] @ C[:3, :3].T, np.eye(3), atol=1e-12)
    assert abs(np.rad2deg(camera_pitch_roll(C[:3, :3])[0]) - 6.57) < 1e-9
