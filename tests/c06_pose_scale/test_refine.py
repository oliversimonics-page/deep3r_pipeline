import numpy as np

from d3p.c06_pose_scale.refine import icp2d, planar_to_4x4, refine_chain, scan_xy

N, INC = 198, 2 * np.pi / 198
ANG0 = -np.pi
# a room with an interior box (so that no direction is degenerate): wall segments (x1, y1, x2, y2)
WALLS = np.array([[0, 0, 6, 0], [6, 0, 6, 4], [6, 4, 0, 4], [0, 4, 0, 0], [2.0, 1.2, 3.2, 1.2], [3.2, 1.2, 3.2, 2.4], [3.2, 2.4, 2.0, 2.4], [2.0, 2.4, 2.0, 1.2],
                  [4.3, 2.8, 5.1, 3.5]], float)


def pose(x, y, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, x], [s, c, y], [0, 0, 1.0]])


def simulate_scan(T):
    """Ranges seen from planar pose T (ray casting against WALLS)."""
    ox, oy, yaw = T[0, 2], T[1, 2], np.arctan2(T[1, 0], T[0, 0])
    a = ANG0 + yaw + np.arange(N) * INC
    d = np.c_[np.cos(a), np.sin(a)]
    r = np.full(N, np.inf)
    for x1, y1, x2, y2 in WALLS:
        e = np.array([x2 - x1, y2 - y1])
        den = d[:, 0] * (-e[1]) - d[:, 1] * (-e[0])
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((x1 - ox) * (-e[1]) - (y1 - oy) * (-e[0])) / den
            u = (d[:, 0] * (y1 - oy) - d[:, 1] * (x1 - ox)) / den
        hit = (t > 0.05) & (u >= 0) & (u <= 1)
        r = np.where(hit & (t < r), t, r)
    return r


def true_path(n=33):
    t = np.linspace(0, 1, n)
    return [pose(0.8 + 3.2 * s, 0.8 + 1.0 * np.sin(3 * s), 0.6 * s) for s in t]


def odometry_from(true, scale=1.1, noise=0.0, seed=0):
    """Odometry = the true relative motions with the translation multiplied by `scale` (the wheel-odometry error), integrated."""
    r = np.random.default_rng(seed)
    out = [true[0].copy()]
    for a, b in zip(true[:-1], true[1:]):
        rel = np.linalg.inv(a) @ b
        rel[:2, 2] *= scale
        rel[:2, 2] += noise * r.normal(size=2)
        out.append(out[-1] @ rel)
    return out


def scans_of(true):
    return [(simulate_scan(T), ANG0, INC) for T in true]


def plen(poses):
    return sum(np.hypot(*(b[:2, 2] - a[:2, 2])) for a, b in zip(poses[:-1], poses[1:]))


def test_icp_recovers_a_known_motion_from_an_offset_start():
    a, b = pose(1.0, 1.0, 0.0), pose(1.15, 1.05, 0.08)
    src, dst = scan_xy(simulate_scan(b), ANG0, INC), scan_xy(simulate_scan(a), ANG0, INC)
    T, rms, inl = icp2d(src, dst, pose(0.10, 0.0, 0.0))
    true = np.linalg.inv(a) @ b
    assert np.abs(T - true).max() < 5e-3 and rms < 0.01 and inl > 0.9


def test_chain_removes_a_10_percent_odometry_distance_error():
    true = true_path()
    odo = odometry_from(true, 1.10)
    out = refine_chain(scans_of(true), odo, stride=4)
    sel = [true[i] for i in out["indices"]]
    assert all(out["accepted"]) and abs(out["factor"] - 1 / 1.10) < 0.02
    assert abs(plen(out["poses"]) / plen(sel) - 1.0) < 0.02                       # refined path within 2 % of the truth
    assert abs(plen([odo[i] for i in out["indices"]]) / plen(sel) - 1.10) < 0.01   # while the odometry itself is 10 % long


def test_refined_poses_stay_close_to_the_true_ones():
    true = true_path()
    out = refine_chain(scans_of(true), odometry_from(true, 1.10, noise=0.002), stride=4)
    for i, T in zip(out["indices"], out["poses"]):
        assert np.hypot(*(T[:2, 2] - true[i][:2, 2])) < 0.08
        assert abs(np.arctan2(T[1, 0], T[0, 0]) - np.arctan2(true[i][1, 0], true[i][0, 0])) < np.deg2rad(2.0)


def test_a_bad_scan_falls_back_to_scaled_odometry():
    true = true_path()
    sc = scans_of(true)
    bad = np.random.default_rng(1).uniform(0.5, 5.0, N)
    sc[8] = (bad, ANG0, INC)                                                       # the scan of one chain frame is garbage
    out = refine_chain(sc, odometry_from(true, 1.10), stride=4)
    assert not all(out["accepted"]) and sum(out["accepted"]) >= len(out["accepted"]) - 2
    sel = [true[i] for i in out["indices"]]
    assert abs(plen(out["poses"]) / plen(sel) - 1.0) < 0.05                        # the fallback uses the window factor, so the length stays right


def test_no_accepted_pair_uses_the_default_factor():
    true = true_path()
    rng = np.random.default_rng(2)
    sc = [(rng.uniform(0.5, 5.0, N), ANG0, INC) for _ in true]
    out = refine_chain(sc, odometry_from(true, 1.0), stride=4, default_factor=0.9)
    assert not any(out["accepted"]) and out["factor"] == 0.9


def test_deterministic_and_first_pose_is_kept():
    true = true_path()
    o = odometry_from(true, 1.1)
    a, b = refine_chain(scans_of(true), o), refine_chain(scans_of(true), o)
    assert all(np.array_equal(x, y) for x, y in zip(a["poses"], b["poses"])) and np.array_equal(a["poses"][0], o[0])


def test_planar_to_4x4():
    T = planar_to_4x4(pose(1.0, 2.0, 0.5), z=0.1)
    assert T.shape == (4, 4) and T[2, 3] == 0.1 and abs(T[0, 3] - 1.0) < 1e-12 and abs(T[1, 0] - np.sin(0.5)) < 1e-12
