import numpy as np

from d3p.c07_placement import frame_owners, window_points

S, H, W = 4, 40, 60
K1 = np.array([[50.0, 0, W / 2], [0, 50.0, H / 2], [0, 0, 1]])


def rot_z(deg):
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


def plane_window(depth_value=2.0):
    depth = np.full((S, H, W), depth_value, np.float32)
    conf = np.full((S, H, W), 5.0, np.float32)
    K = np.tile(K1, (S, 1, 1))
    c2w = np.tile(np.eye(4), (S, 1, 1))
    for k in range(S):
        c2w[k, :3, 3] = [0.1 * k, 0, 0]
    return depth, conf, K, c2w


def test_known_transform_puts_points_exactly_where_expected():
    depth, conf, K, c2w = plane_window(2.0)
    s, R, t = 1.5, rot_z(30), np.array([1.0, -2.0, 0.5])
    out = window_points(depth, conf, K, c2w, (s, R, t), [10, 11, 12, 13], {11}, conf_quantile=0.0, max_range_m=99, min_range_m=0.0, step=4)
    assert set(out["frame"]) == {11} and len(out["points"]) > 0
    # model point = camera centre + ((u - cx)/f * d, (v - cy)/f * d, d) with the frame-1 centre (0.1, 0, 0)
    v, u = np.mgrid[0:H:4, 0:W:4]
    pm = np.c_[(u.reshape(-1) - W / 2) / 50.0 * 2.0 + 0.1, (v.reshape(-1) - H / 2) / 50.0 * 2.0, np.full(u.size, 2.0)]
    expected = s * pm @ R.T + t
    assert np.abs(out["points"] - expected).max() < 1e-9


def test_confidence_filter_cuts_at_the_given_quantile():
    depth, conf, K, c2w = plane_window()
    conf = np.random.default_rng(0).uniform(1, 10, conf.shape).astype(np.float32)
    keep = {0, 1, 2, 3}
    full = window_points(depth, conf, K, c2w, (1.0, np.eye(3), np.zeros(3)), [0, 1, 2, 3], keep, conf_quantile=0.0, max_range_m=99, min_range_m=0)
    cut = window_points(depth, conf, K, c2w, (1.0, np.eye(3), np.zeros(3)), [0, 1, 2, 3], keep, conf_quantile=0.30, max_range_m=99, min_range_m=0)
    assert 0.68 < len(cut["points"]) / len(full["points"]) < 0.72


def test_the_confidence_threshold_is_per_window_not_per_kept_frame():
    depth, conf, K, c2w = plane_window()
    conf = conf.copy()
    conf[0] = 1.0                                                           # frame 0 has low confidence everywhere
    a = window_points(depth, conf, K, c2w, (1.0, np.eye(3), np.zeros(3)), [0, 1, 2, 3], {1}, conf_quantile=0.30, max_range_m=99, min_range_m=0)
    assert len(a["points"]) > 0                                             # frame 1 is not cut just because it is the only kept frame


def test_range_filter_uses_metres_after_scaling():
    depth, conf, K, c2w = plane_window()
    depth = np.tile(np.linspace(0.2, 4.0, W, dtype=np.float32), (S, H, 1))   # model depth grows from 0.2 to 4 along the image
    s = 1.5
    out = window_points(depth, conf, K, c2w, (s, np.eye(3), np.zeros(3)), [0, 1, 2, 3], {0, 1, 2, 3}, conf_quantile=0.0, max_range_m=3.0, min_range_m=0.25)
    assert out["range_m"].max() <= 3.0 and out["range_m"].min() >= 0.25 and len(out["points"]) > 0
    far = window_points(depth, conf, K, c2w, (s, np.eye(3), np.zeros(3)), [0, 1, 2, 3], {0, 1, 2, 3}, conf_quantile=0.0, max_range_m=99, min_range_m=0)
    assert len(far["points"]) > len(out["points"])                           # the cut removed points on both ends
    # the range is the camera distance: |p_map - camera centre| equals the stored range
    for f in set(out["frame"]):
        m = out["frame"] == f
        centre = s * c2w[f, :3, 3]
        assert np.allclose(np.linalg.norm(out["points"][m] - centre, axis=1), out["range_m"][m], atol=1e-6)


def test_invalid_depth_pixels_are_dropped():
    depth, conf, K, c2w = plane_window()
    depth[:, :, :10] = np.nan
    depth[:, :, 10:20] = 0.0
    out = window_points(depth, conf, K, c2w, (1.0, np.eye(3), np.zeros(3)), [0, 1, 2, 3], {0}, conf_quantile=0.0, max_range_m=99, min_range_m=0)
    assert np.all(np.isfinite(out["points"])) and len(out["points"]) < (H // 4 + 1) * (W // 4 + 1)


def test_nothing_kept_gives_an_empty_result():
    depth, conf, K, c2w = plane_window()
    out = window_points(depth, conf, K, c2w, (1.0, np.eye(3), np.zeros(3)), [0, 1, 2, 3], set())
    assert out["points"].shape == (0, 3) and len(out["frame"]) == 0


def win(i, start, n=32, valid=True):
    return {"id": i, "frame_indices": list(range(start, start + n)), "valid": valid}


def test_overlap_owner_is_the_window_whose_centre_is_closest():
    own = frame_owners([win(0, 0), win(1, 24)])                              # shared keyframes 24..31
    assert [own[f] for f in range(24, 32)] == [0, 0, 0, 0, 1, 1, 1, 1]        # 24-27 are closer to the centre of window 0, 28-31 to that of window 1
    assert own[0] == 0 and own[55] == 1 and len(own) == 56


def test_ties_go_to_the_lower_window_id():
    own = frame_owners([win(1, 8, n=17), win(0, 0, n=17)])                    # keyframe 8 is the exact centre of both
    assert own[8] == 0


def test_invalid_windows_own_nothing_and_neighbours_take_over():
    own = frame_owners([win(0, 0), win(1, 24, valid=False), win(2, 48)])
    assert not any(own[f] == 1 for f in own)
    assert 40 not in own and own[24] == 0 and own[48] == 2                    # keyframes only covered by the invalid window have no owner
    assert frame_owners([win(0, 0, valid=False)]) == {}


def test_every_keyframe_of_valid_windows_has_exactly_one_owner_and_order_does_not_matter():
    ws = [win(0, 0), win(1, 24), win(2, 48), win(3, 68)]
    a, b = frame_owners(ws), frame_owners(list(reversed(ws)))
    assert a == b and set(a) == set(range(100))
