import numpy as np
import pytest

from d3p.c05_vggt_omega import compare_windows, fov_deg, pack_window, validate_window, w2c_to_c2w

S, H, W = 32, 294, 518


def mock_model_outputs(seed=0):
    """What the real model returns, with the shapes it returns (w2c (S,3,4), K (S,3,3), depth (S,H,W,1), conf (S,H,W))."""
    r = np.random.default_rng(seed)
    ang = np.deg2rad(5.0) * np.arange(S)
    extr = np.zeros((S, 3, 4))
    for i, a in enumerate(ang):
        extr[i, :3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
        extr[i, :3, 3] = [0.02 * i, 0, 0]
    K = np.tile(np.array([[600.0, 0, W / 2], [0, 600.0, H / 2], [0, 0, 1]]), (S, 1, 1))
    return extr, K, r.uniform(0.5, 5.0, (S, H, W, 1)), r.uniform(1.0, 9.0, (S, H, W))


def packed(seed=0):
    extr, K, d, c = mock_model_outputs(seed)
    return pack_window(range(100, 100 + S), extr, K, d, c, ms=5000.0, peak_mem_gb=7.5)


def test_packed_window_satisfies_the_contract():
    assert validate_window(packed()) == []


def test_shapes_and_types():
    w = packed()
    assert w["depth"].shape == (S, H, W) and w["depth"].dtype == np.float16 and w["conf"].dtype == np.float16
    assert w["c2w"].shape == (S, 4, 4) and w["K"].shape == (S, 3, 3) and list(w["image_hw"]) == [H, W]


def test_c2w_is_the_inverse_of_w2c():
    extr, *_ = mock_model_outputs()
    c2w = w2c_to_c2w(extr)
    m = np.tile(np.eye(4), (S, 1, 1))
    m[:, :3, :4] = extr
    assert np.allclose(c2w @ m, np.eye(4), atol=1e-9)


def test_fov_from_intrinsics():
    K = np.array([[[1000.0, 0, 500], [0, 1000.0, 300], [0, 0, 1]]])
    h, v = fov_deg(K, (600, 1000))[0]
    assert abs(h - np.degrees(2 * np.arctan(0.5))) < 1e-9 and abs(v - np.degrees(2 * np.arctan(0.3))) < 1e-9


def test_validator_catches_each_kind_of_violation():
    w = packed()
    bad = dict(w)
    del bad["conf"]
    assert any("missing" in p for p in validate_window(bad))
    assert any("expected 32" in p for p in validate_window({**w, "frame_indices": w["frame_indices"][:30]}))
    assert any("float16" in p for p in validate_window({**w, "depth": w["depth"].astype(np.float32)}))
    nan = w["c2w"].copy()
    nan[3, 0, 3] = np.nan
    assert any("non-finite" in p for p in validate_window({**w, "c2w": nan}))
    skew = w["c2w"].copy()
    skew[5, :3, :3] *= 2.0
    assert any("rigid" in p for p in validate_window({**w, "c2w": skew}))
    k = w["K"].copy()
    k[0, 0, 0] = -1
    assert any("focal" in p for p in validate_window({**w, "K": k}))


def test_identical_runs_compare_as_identical_and_perturbed_runs_are_detected():
    a, b = packed(0), packed(0)
    c = compare_windows(a, b)
    assert c["centre_diff_rel_to_spread_max"] == 0 and c["rotation_diff_deg_max"] < 1e-4 and c["depth_rel_diff_p99"] == 0
    extr, K, d, conf = mock_model_outputs(0)
    extr = extr.copy()
    extr[:, :3, 3] += 0.01
    p = pack_window(range(100, 100 + S), extr, K, d * 1.02, conf, 1.0, 1.0)
    c2 = compare_windows(a, p)
    assert c2["centre_diff_rel_to_spread_max"] > 0 and 0.015 < c2["depth_rel_diff_median"] < 0.025


@pytest.mark.parametrize("trailing", [True, False])
def test_depth_with_or_without_trailing_axis_is_accepted(trailing):
    extr, K, d, c = mock_model_outputs()
    w = pack_window(range(S), extr, K, d if trailing else d[..., 0], c[..., None] if trailing else c, 1.0, 1.0)
    assert validate_window(w) == []
