import numpy as np

from d3p.c03_evaluation.baselines import fit_plane_ransac, floor_scale, sim3_variants, unproject_window
from d3p.c06_pose_scale.sim3 import fit_sim3

N_UP = np.array([0.0, -1.0, 0.0])                       # OpenCV camera frame: y points down, so "up" is -y (a level camera)


def floor_points(dist, n=2000, seed=0, tilt_deg=0.0, noise=0.0):
    """Points of a floor plane `dist` below the camera (camera at the origin), in the camera frame, for a level camera (optionally tilted plane)."""
    r = np.random.default_rng(seed)
    x, z = r.uniform(-1.5, 1.5, n) * dist * 8, r.uniform(1.0, 4.0, n) * dist * 8
    a = np.deg2rad(tilt_deg)
    y = dist + np.tan(a) * z
    return np.c_[x, y, z] + noise * dist * r.normal(size=(n, 3))


def test_plane_ransac_finds_a_known_plane():
    rng = np.random.default_rng(0)
    n, d, frac = fit_plane_ransac(floor_points(0.1), rng)
    assert abs(abs(n @ N_UP) - 1) < 1e-6 and abs(abs(d) - 0.1) < 1e-6 and frac > 0.99


def test_floor_scale_recovers_the_true_scale():
    s_true, h = 2.2, 0.234
    pts = [floor_points(h / s_true, seed=i, noise=0.005) for i in range(10)]
    s, n = floor_scale(pts, [h] * 10, [N_UP] * 10)
    assert n == 10 and abs(s / s_true - 1) < 0.01


def test_floor_scale_uses_the_median_and_survives_bad_frames():
    s_true, h = 1.5, 0.234
    pts = [floor_points(h / s_true, seed=i) for i in range(9)] + [floor_points(h / 5.0, seed=99)]    # one frame sees a "floor" at the wrong distance
    s, n = floor_scale(pts, [h] * 10, [N_UP] * 10)
    assert abs(s / s_true - 1) < 0.01 and n == 10


def test_tilted_planes_are_rejected():
    s, n = floor_scale([floor_points(0.1, tilt_deg=40.0)], [0.234], [N_UP])          # a wall-like plane, not a floor
    assert s is None and n == 0


def test_a_plane_above_the_camera_is_rejected():
    s, n = floor_scale([floor_points(0.1) * [1, -1, 1]], [0.234], [N_UP])            # plane above the camera: d would be positive
    assert s is None


def test_random_clutter_gives_no_floor():
    pts = np.random.default_rng(3).uniform(-1, 1, (1500, 3))
    s, n = floor_scale([pts], [0.234], [N_UP])
    assert s is None and n == 0


def test_too_few_points_give_no_floor():
    assert floor_scale([floor_points(0.1, n=20)], [0.234], [N_UP]) == (None, 0)


def poses(S=32):
    t = np.linspace(0, 1, S)
    out = np.tile(np.eye(4), (S, 1, 1))
    out[:, :3, 3] = np.c_[1.5 * t * np.cos(2 * t), 1.5 * t * np.sin(2 * t), 0.23 + 0 * t]
    for i, a in enumerate(60 * t):
        a = np.deg2rad(a)
        out[i, :3, :3] = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
    return out


def test_baseline_variants_scale_as_defined():
    rb = poses()
    s_true = 2.5
    m = rb.copy()
    m[:, :3, 3] = rb[:, :3, 3] / s_true
    v = sim3_variants(m, rb, s_floor=2.4)
    assert v["1_model_scale"][0] == 1.0 and v["2_floor_scale"][0] == 2.4 and abs(v["3_pose_scale"][0] - s_true) < 1e-9
    for name, (s, R, t) in v.items():                                                    # all three share one rotation, and align the camera centroids
        assert np.allclose(R, v["3_pose_scale"][1], atol=1e-9), name
        assert np.allclose((s * m[:, :3, 3] @ R.T + t).mean(0), rb[:, :3, 3].mean(0), atol=1e-9), name


def test_baseline_3_respects_the_spread_gate_and_baseline_2_needs_a_floor():
    rb = poses()
    rb[:, :3, 3] *= 0.01                                                                  # camera centres within ~2 cm
    v = sim3_variants(rb.copy(), rb, s_floor=None)
    assert v["3_pose_scale"] is None and v["2_floor_scale"] is None and v["1_model_scale"] is not None


def test_unproject_window_shapes_and_a_known_depth():
    S, H, W = 2, 60, 80
    depth = np.full((S, H, W), 2.0, np.float16)
    conf = np.full((S, H, W), 5.0, np.float16)
    K = np.tile(np.array([[100.0, 0, W / 2], [0, 100.0, H / 2], [0, 0, 1]]), (S, 1, 1))
    c2w = np.tile(np.eye(4), (S, 1, 1))
    c2w[1, :3, 3] = [1.0, 0, 0]
    world, fid, lower = unproject_window(depth, conf, K, c2w, step=4)
    assert world.shape[1] == 3 and set(fid) == {0, 1} and len(lower) == S
    assert np.allclose(world[fid == 0][:, 2], 2.0) and np.allclose(world[fid == 1][:, 2], 2.0)
    assert np.allclose(world[fid == 1][:, 0] - 1.0, world[fid == 0][:, 0], atol=1e-6)    # the second camera is shifted by 1 m in x
    assert np.all(lower[0][:, 1] > 0)                                                      # lower image part: positive y (down) in the camera frame
