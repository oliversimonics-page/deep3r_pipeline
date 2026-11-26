import numpy as np
import pytest

from d3p.c10_baselines import fit_view, metric_depth, robust_line, view_points


def synth(a=0.8, b=0.05, n=300, noise=0.0, outliers=0.0, seed=0):
    r = np.random.default_rng(seed)
    z = r.uniform(0.8, 5.0, n)
    d = ((1.0 / z) - b) / a
    z_meas = z * (1 + noise * r.normal(size=n))
    bad = r.uniform(size=n) < outliers
    d = np.where(bad, d * r.uniform(0.3, 3.0, n), d)
    return z_meas, d, z


def test_recovers_known_disparity_affine():
    z, d, _ = synth()
    f = fit_view(z, d)
    assert f["valid"] and f["a"] == pytest.approx(0.8, rel=1e-3) and f["b"] == pytest.approx(0.05, abs=1e-3)


def test_metric_depth_matches_truth_with_noise_and_outliers():
    z, d, ztrue = synth(noise=0.03, outliers=0.15)
    f = fit_view(z, d)
    err = np.abs(metric_depth(d, f) / ztrue - 1)
    assert f["valid"] and np.median(err) < 0.04


def test_depth_mode_is_linear_in_depth():
    r = np.random.default_rng(1)
    z = r.uniform(1, 4, 200)
    f = fit_view(z, (z - 0.2) / 1.5, mode="depth")
    assert f["a"] == pytest.approx(1.5, rel=1e-3) and f["b"] == pytest.approx(0.2, abs=1e-3)


def test_flat_stripe_or_few_pairs_is_invalid():
    z = np.full(100, 2.0) * (1 + 0.01 * np.random.default_rng(0).normal(size=100))
    assert not fit_view(z, 1 / z)["valid"] and "spread" in fit_view(z, 1 / z)["reason"]
    assert "pairs" in fit_view(np.array([1.0, 2.0]), np.array([1.0, 0.5]))["reason"]


def test_non_monotone_fit_is_rejected():
    z = np.linspace(1, 4, 100)
    assert not fit_view(z, 1 / z * -1.0 + 5)["valid"]


def test_robust_line_degenerate():
    assert robust_line(np.ones(50), np.arange(50.0)) is None


def test_view_points_geometry_and_range_cut():
    K = np.array([[100.0, 0, 50], [0, 100.0, 40], [0, 0, 1]])
    z = np.full((80, 100), 2.0)
    T = np.eye(4)
    T[:3, 3] = [1.0, 0, 0]
    P = view_points(z, K, T, step=10)
    assert len(P) > 0 and np.allclose(P[:, 2], 2.0) and P[:, 0].min() < 1.0 < P[:, 0].max()
    assert len(view_points(np.full((80, 100), 5.0), K, T)) == 0
    assert len(view_points(np.full((80, 100), 0.1), K, T)) == 0


def test_metric_depth_masks_nonpositive_disparity():
    z = metric_depth(np.array([0.0, 1.0]), {"a": 1.0, "b": -0.5})
    assert np.isnan(z[0]) and z[1] == pytest.approx(2.0)
