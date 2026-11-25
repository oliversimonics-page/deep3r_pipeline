import numpy as np

from d3p.c03_evaluation import ate_se2, bootstrap_ci, floor_stats, loo_split, slab_agreement

N = 198
INC = 2 * np.pi / N
ANG = -np.pi + INC * np.arange(N)


def room_scan():
    """Rectangular room 6 x 4 m, sensor at the centre: exact ranges of every beam."""
    c, s = np.cos(ANG), np.sin(ANG)
    with np.errstate(divide="ignore"):
        r = np.minimum(np.where(c != 0, 3.0 / np.abs(c), np.inf), np.where(s != 0, 2.0 / np.abs(s), np.inf))
    return r


def cloud_of(r, scale=1.0, z=0.0, per_beam=3, jitter=0.0, seed=0):
    rng = np.random.default_rng(seed)
    pts = []
    for i in range(N):
        for k in range(per_beam):
            a = ANG[i] + (k - 1) * INC * 0.2
            rr = r[i] * scale * (1 + jitter * rng.normal())
            pts.append([rr * np.cos(a), rr * np.sin(a), z + 0.005 * rng.normal()])
    return np.array(pts)


def test_perfect_cloud_scores_100_percent_and_median_one():
    r = room_scan()
    m = slab_agreement(cloud_of(r), r, ANG[0], INC)
    assert m["hit_rate"] == 1.0 and m["coverage"] == 1.0 and abs(m["median_ratio"] - 1.0) < 1e-3


def test_cloud_shortened_by_10_percent_gives_median_0_9_and_inverse_is_1_11():
    r = room_scan()
    assert abs(slab_agreement(cloud_of(r, 0.9), r, ANG[0], INC)["median_ratio"] - 0.9) < 0.01
    # the plan's check: a cloud 10 % too short means the LiDAR/cloud ratio is 1/0.9 = 1.11
    m = slab_agreement(cloud_of(r, 0.9), r, ANG[0], INC)
    assert abs(1 / m["median_ratio"] - 1.11) < 0.01


def test_tolerance_band_edges():
    r = room_scan()
    assert slab_agreement(cloud_of(r, 0.85), r, ANG[0], INC)["hit_rate"] == 1.0      # 15 % short: inside +-20 %
    assert slab_agreement(cloud_of(r, 0.75), r, ANG[0], INC)["hit_rate"] == 0.0      # 25 % short: outside


def test_points_outside_the_slab_are_ignored():
    r = room_scan()
    m = slab_agreement(cloud_of(r, z=0.10), r, ANG[0], INC)         # cloud 10 cm above the plane, slab is +-3 cm
    assert m["coverage"] == 0.0 and m["hit_rate"] == 0.0 and np.isnan(m["median_ratio"])


def test_partial_cloud_counts_uncovered_beams_as_misses():
    r = room_scan()
    p = cloud_of(r)
    p = p[p[:, 0] > 0]                                              # only the forward half
    m = slab_agreement(p, r, ANG[0], INC)
    assert 0.45 < m["coverage"] < 0.55 and abs(m["hit_rate"] - m["coverage"]) < 1e-9


def test_body_returns_and_invalid_beams_are_dropped():
    r = room_scan()
    r[:10] = 0.1                                                    # robot body, below min_range
    r[10:20] = np.nan
    r[20:30] = 100.0                                                # driver "no return"
    m = slab_agreement(cloud_of(room_scan()), r, ANG[0], INC)
    assert m["n_beams"] == N - 30


def test_beam_subset_evaluates_only_those_beams():
    r = room_scan()
    sub = np.arange(0, N, 2)
    assert slab_agreement(cloud_of(r), r, ANG[0], INC, beam_subset=sub)["n_beams"] == len(sub)


def test_floor_plane_of_known_height():
    rng = np.random.default_rng(1)
    pts = np.c_[rng.uniform(-3, 3, (2000, 2)), -0.010 + 0.004 * rng.normal(size=2000)]
    f = floor_stats(pts, floor_z=-0.010)
    assert abs(f["median_offset_m"]) < 0.001 and f["iqr_m"] < 0.01 and f["below_floor_fraction"] == 0.0
    low = floor_stats(pts - [0, 0, 0.05], floor_z=-0.010)           # whole cloud 5 cm too low
    assert abs(low["median_offset_m"] + 0.05) < 0.001 and low["below_floor_fraction"] > 0.99


def test_ate_is_zero_for_a_rigid_motion_and_detects_noise_and_scale():
    t = np.linspace(0, 6, 100)
    ref = np.c_[2 * np.cos(t), 1.2 * np.sin(t)]
    th = 0.7
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    assert ate_se2(ref @ R.T + [3.0, -1.0], ref) < 1e-9
    noisy = ref + 0.02 * np.random.default_rng(0).normal(size=ref.shape)
    assert 0.015 < ate_se2(noisy, ref) < 0.03
    assert ate_se2(ref * 1.2, ref) > 0.1                            # a rigid alignment must not hide a scale error


def test_loo_split_is_disjoint_complete_and_deterministic():
    for block in (1, 7):
        fit, ev = loo_split(100, 0.5, seed=3, block=block)
        assert set(fit).isdisjoint(ev) and set(fit) | set(ev) == set(range(100))
        assert 0.4 < len(fit) / 100 < 0.6
        f2, e2 = loo_split(100, 0.5, seed=3, block=block)
        assert np.array_equal(fit, f2) and np.array_equal(ev, e2)


def test_loo_block_split_keeps_neighbours_together():
    fit, ev = loo_split(100, 0.5, seed=0, block=10)
    assert all(((i // 10) * 10 in set(fit)) or ((i // 10) * 10 in set(ev)) for i in range(100))
    assert not any((i in set(fit)) != ((i // 10) * 10 in set(fit)) for i in range(100))


def test_bootstrap_ci_contains_the_truth_and_shrinks_with_n():
    rng = np.random.default_rng(0)
    small, large = rng.normal(5.0, 1.0, 30), rng.normal(5.0, 1.0, 3000)
    e1, lo1, hi1 = bootstrap_ci(small, np.mean, n=500)
    e2, lo2, hi2 = bootstrap_ci(large, np.mean, n=500)
    assert lo1 < 5.0 < hi1 and lo2 < 5.0 < hi2 and (hi2 - lo2) < (hi1 - lo1)
    assert bootstrap_ci(small, np.mean, n=500) == (e1, lo1, hi1)    # same seed -> identical
    assert all(np.isnan(bootstrap_ci([], np.mean)))


def test_low_quantile_compares_the_first_surface_of_a_layered_cloud():
    r = room_scan()
    near = cloud_of(r, 1.0)
    far = cloud_of(r, 1.6)                                           # a second layer behind the wall along every bearing (e.g. seen from another pose)
    both = np.vstack([near, far])
    med = slab_agreement(both, r, ANG[0], INC)
    first = slab_agreement(both, r, ANG[0], INC, quantile=0.2)
    assert abs(first["median_ratio"] - 1.0) < 0.01 and first["hit_rate"] == 1.0
    assert med["median_ratio"] > 1.1                                  # the median is pulled towards the second layer
    assert slab_agreement(near, r, ANG[0], INC, quantile=0.5)["median_ratio"] == slab_agreement(near, r, ANG[0], INC)["median_ratio"]
