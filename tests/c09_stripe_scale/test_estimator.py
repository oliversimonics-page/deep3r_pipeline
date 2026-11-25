import numpy as np
import pytest

from d3p.c09_stripe_scale import leave_one_out, stripe_scale, theil_sen_with_offset

P = {"min_range_m": 0.25, "max_range_m": 8.0, "edge_rel_grad": 0.10, "edge_dilate_px": 5, "conf_quantile": 0.30, "margin_px": 8, "min_pairs_view": 15, "min_pairs_window": 150,
     "min_views_window": 8, "mad_gate": 3.0, "min_inlier_fraction": 0.5, "max_se_rel": 0.05, "narrow_spread": 1.3, "bootstrap_n": 100}


def make_views(s_true, n_views=32, per_view=14, noise=0.03, outlier_frac=0.0, z_lo=1.0, z_hi=4.0, seed=0):
    """Synthetic pairs: z_lidar uniform, model depth = z / s_true, LiDAR noise multiplicative (3 %), a share of gross outliers (wrong surface: ratio 0.3x or 3x)."""
    r = np.random.default_rng(seed)
    views = []
    for _ in range(n_views):
        z = r.uniform(z_lo, z_hi, per_view)
        zl = z * (1 + noise * r.normal(size=per_view))
        d = z / s_true
        out = r.uniform(size=per_view) < outlier_frac
        d = np.where(out, d * r.choice([0.3, 3.0], per_view), d)
        views.append({"z_lidar": zl, "depth": d, "ratio": zl / d})
    return views


@pytest.mark.parametrize("s", [0.3, 1.0, 2.5])
def test_scale_recovered_within_3_percent_with_3_percent_lidar_noise(s):
    out = stripe_scale(make_views(s), P)
    assert out["valid"] and abs(out["s_B"] / s - 1) < 0.03


@pytest.mark.parametrize("frac", [0.1, 0.2, 0.3])
def test_scale_survives_up_to_30_percent_gross_outliers(frac):
    errs = [abs(stripe_scale(make_views(2.0, outlier_frac=frac, seed=k), P)["s_B"] / 2.0 - 1) for k in range(8)]
    assert max(errs) < 0.03


def test_scale_invariance():
    v = make_views(2.0)
    k = 3.7
    scaled = [{**x, "depth": x["depth"] * k, "ratio": x["ratio"] / k} for x in v]
    assert abs(stripe_scale(scaled, P)["s_B"] * k / stripe_scale(v, P)["s_B"] - 1) < 1e-9


def test_permutation_invariance_over_views_and_pairs():
    v = make_views(1.5)
    a = stripe_scale(v, P)
    rng = np.random.default_rng(5)
    shuffled = [dict(zip(x, [y[idx] for y in x.values()])) for x in v for idx in [rng.permutation(len(x["ratio"]))]]
    b = stripe_scale([shuffled[i] for i in rng.permutation(len(shuffled))], P)
    assert a["s_B"] == b["s_B"] and abs(a["se_rel"] - b["se_rel"]) < 0.02          # the bootstrap resamples views: equal up to its own noise


def test_narrow_range_is_flagged_but_the_estimate_holds():
    out = stripe_scale(make_views(2.0, z_lo=3.0, z_hi=3.1), P)
    assert out["narrow"] and out["valid"] and abs(out["s_B"] / 2.0 - 1) < 0.03
    wide = stripe_scale(make_views(2.0, z_lo=1.0, z_hi=4.0), P)
    assert not wide["narrow"] and wide["range_spread"] > 1.3


def test_validity_gates():
    few_pairs = stripe_scale(make_views(2.0, n_views=32, per_view=3), P)
    assert not few_pairs["valid"] and few_pairs["s_B"] is None and "pairs" in few_pairs["reason"] and few_pairs["s_B_unvalidated"] is not None
    few_views = stripe_scale(make_views(2.0, n_views=4, per_view=60), P)
    assert not few_views["valid"] and "views" in few_views["reason"]
    junk = stripe_scale(make_views(2.0, outlier_frac=0.9), P)
    assert not junk["valid"]
    assert stripe_scale([], P)["reason"] == "0 pairs"
    noisy = stripe_scale(make_views(2.0, n_views=9, per_view=17, noise=0.8), P)            # few pairs, very noisy: the bootstrap standard error exceeds the limit
    assert not noisy["valid"] and "standard error" in noisy["reason"]
    assert stripe_scale(make_views(2.0, noise=0.5), P)["valid"]                            # 448 pairs of 50 % noise still give a precise median: valid


def test_bootstrap_standard_error_scales_with_noise_and_data_size():
    se = lambda **kw: stripe_scale(make_views(2.0, **kw), P)["se_rel"]  # noqa: E731
    assert se(noise=0.10) > 2 * se(noise=0.02)
    assert se(n_views=8) > se(n_views=64)


def test_theil_sen_diagnostic_finds_an_offset_that_the_ratio_model_ignores():
    r = np.random.default_rng(0)
    d = r.uniform(0.3, 2.0, 500)
    z = 2.0 * d + 0.4                                                          # the model depth has a 0.4 m offset: the ratio model is wrong
    slope, off = theil_sen_with_offset(z, d)
    assert abs(slope - 2.0) < 1e-6 and abs(off - 0.4) < 1e-6
    slope0, off0 = theil_sen_with_offset(2.0 * d, d)
    assert abs(slope0 - 2.0) < 1e-6 and abs(off0) < 1e-6


def test_leave_one_out_error_is_small_for_consistent_pairs_and_grows_with_noise():
    good = leave_one_out(make_views(2.0), P)
    assert good["n_splits_used"] >= 15 and good["median_abs_error"] < 0.03
    assert leave_one_out(make_views(2.0, noise=0.3, outlier_frac=0.2), P)["median_abs_error"] > 3 * good["median_abs_error"]
    # known limit: the halves are random view blocks, so a window that mixes two scales gives the same mixture in both halves and a small error (see the docstring)
    v = make_views(2.0)
    mixed = [{**x, "ratio": x["ratio"] * (1.0 if i < 16 else 1.4), "depth": x["depth"] / (1.0 if i < 16 else 1.4)} for i, x in enumerate(v)]
    assert leave_one_out(mixed, P)["median_abs_error"] < 0.1
    assert stripe_scale(mixed, P)["mad_rel"] > 3 * stripe_scale(v, P)["mad_rel"]           # the within-window scatter is what reveals the mixture


def test_deterministic():
    v = make_views(1.3)
    a, b = stripe_scale(v, P), stripe_scale(v, P)
    assert a["s_B"] == b["s_B"] and a["se_rel"] == b["se_rel"]
    assert np.array_equal(leave_one_out(v, P)["errors"], leave_one_out(v, P)["errors"])
