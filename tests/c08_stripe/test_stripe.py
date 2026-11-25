import numpy as np

from d3p.c01_contract.synth_bag import OPTICAL
from d3p.c08_stripe import STAGES, depth_edge_mask, view_pairs, view_quality
from d3p.common import se3

H, W = 384, 688
KM = np.array([[779.0, 0, 344.0], [0, 779.0, 192.0], [0, 0, 1]])        # the model's own intrinsics (differ from the true camera on purpose)
LZ, CX, CZ, XWALL = 0.122, 0.05, 0.22, 3.5
P = {"min_range_m": 0.25, "max_range_m": 8.0, "edge_rel_grad": 0.10, "edge_dilate_px": 5, "conf_quantile": 0.30, "margin_px": 8, "min_pairs_view": 15,
     "min_pairs_window": 150, "min_views_window": 8, "mad_gate": 3.0}
T_BO = se3.make(OPTICAL, [CX, 0.0, CZ])


def wall_scan(n=198, xwall=XWALL):
    ang = -np.pi + 2 * np.pi / n * np.arange(n)
    r = np.full(n, np.nan)
    fwd = np.cos(ang) > 0.05
    r[fwd] = xwall / np.cos(ang[fwd])
    return r, -np.pi, 2 * np.pi / n


def flat_depth(s_true, xwall=XWALL):
    """Model depth of a fronto-parallel wall: constant z-depth (xwall - CX) metres, i.e. (xwall - CX) / s_true model units."""
    return np.full((H, W), (xwall - CX) / s_true, np.float32), np.full((H, W), 5.0, np.float32)


def pairs(depth, conf, scan=None, mask=None, thr=0.0, **kw):
    r, a0, inc = scan or wall_scan()
    return view_pairs(r, a0, inc, T_BO, depth, conf, KM, LZ, {**P, **kw}, thr, mask)


def test_pairs_recover_the_true_scale_exactly_on_a_flat_wall():
    for s in (0.4, 1.0, 2.5):
        d, c = flat_depth(s)
        out = pairs(d, c)
        assert len(out["beam"]) > 10 and np.allclose(out["ratio"], s, rtol=1e-6)


def test_the_model_intrinsics_decide_the_pixel_but_not_the_ratio_on_a_wall():
    d, c = flat_depth(2.0)
    a = pairs(d, c)
    KM2 = KM.copy()
    KM2[0, 0] = 820.0                                                         # a different model focal length moves the pixels, not the (constant) wall depth
    r, a0, inc = wall_scan()
    b = view_pairs(r, a0, inc, T_BO, d, c, KM2, LZ, P, 0.0, None)
    assert np.abs(a["u"][:len(b["u"])] - b["u"][:len(a["u"])]).max() > 0.5 or len(a["u"]) != len(b["u"])
    assert np.allclose(b["ratio"], 2.0, rtol=1e-6)


def test_depth_scaled_by_k_scales_the_ratio_by_one_over_k():
    d, c = flat_depth(2.0)
    assert np.allclose(pairs(d * 4.0, c)["ratio"], 0.5, rtol=1e-6)


def test_each_filter_removes_exactly_what_it_should():
    d, c = flat_depth(1.0)
    base = pairs(d, c)
    n0 = len(base["beam"])
    r, a0, inc = wall_scan()
    near = r.copy()
    near[base["beam"][:5]] = 0.1                                             # five usable beams hit the robot body
    assert len(pairs(d, c, (near, a0, inc))["beam"]) == n0 - 5
    far = r.copy()
    far[base["beam"][:3]] = 9.0                                              # three usable beams beyond the e-manual range
    assert len(pairs(d, c, (far, a0, inc))["beam"]) == n0 - 3
    # behind the camera: the rear half of the scan never projects; the beams of the rear hemisphere are not even valid returns here
    rear = r.copy()
    rear[np.isnan(rear)] = 2.0
    out = pairs(d, c, (rear, a0, inc))
    assert len(out["beam"]) == n0                                             # rear beams are dropped by the front/in-image stages, the same pairs remain
    dn = d.copy()
    dn[:, :] = np.nan
    assert len(pairs(dn, c)["beam"]) == 0
    cl = c.copy()
    cl[:, : W // 2] = 0.1                                                     # low confidence on the left half of the image
    out = pairs(d, cl, thr=1.0)
    assert 0 < len(out["beam"]) < n0 and np.all(out["u"] >= W // 2 - 1)
    for name, count in zip(STAGES, base["counts"]):
        assert count >= n0
    assert base["counts"] == sorted(base["counts"], reverse=True) and base["counts"][-1] == n0


def test_points_on_a_depth_discontinuity_are_rejected():
    d, c = flat_depth(1.0)
    d[:, W // 2:] *= 2.0                                                      # a depth step in the middle of the image
    mask = depth_edge_mask(d, 0.10, 5)
    assert mask[:, W // 2 - 5: W // 2 + 5].all() and not mask[:, 10:W // 2 - 10].any() and not mask[:, W // 2 + 10: W - 10].any()
    out = pairs(d, c)
    assert np.all(np.abs(out["u"] - W // 2) > 5) and len(out["beam"]) > 5


def test_edge_mask_follows_the_dilation_and_the_threshold_without_wrap_around():
    d = np.full((40, 60), 2.0, np.float32)
    d[:, 30:] = 2.2                                                           # 10 % step
    assert not depth_edge_mask(d, rel_grad=0.2, dilate_px=3).any() or depth_edge_mask(d, 0.2, 3).sum() == 0
    m = depth_edge_mask(d, 0.02, 3)
    assert m[:, 27:33].all() and not m[:, 0:20].any() and not m[:, 40:].any()
    flat = depth_edge_mask(np.full((40, 60), 2.0, np.float32), 0.1, 5)
    assert not flat.any()                                                     # the border does not wrap around and does not count as an edge


def test_median_of_the_3x3_patch_rejects_single_pixel_spikes():
    d, c = flat_depth(1.0)
    base = pairs(d, c)
    ui, vi = np.round(base["u"]).astype(int), np.round(base["v"]).astype(int)
    d2 = d.copy()
    d2[vi, ui] = 100.0                                                        # a spike exactly at every projected pixel
    out = pairs(d2, c, mask=np.zeros((H, W), bool))
    assert np.allclose(out["ratio"], 1.0, rtol=1e-6)


def test_view_quality_flags_weak_views_and_the_range_spread():
    d, c = flat_depth(1.0)
    q = view_quality(pairs(d, c), P)
    assert q["usable"] > 15 and not q["weak"] and abs(q["range_spread"] - 1.0) < 1e-9          # a fronto-parallel wall: every point has the same optical-axis distance
    r0, a00, inc0 = wall_scan()
    ang = a00 + inc0 * np.arange(len(r0))
    two = np.where(ang < 0, 3.5, 5.0) / np.cos(ang)                          # two walls at 3.5 m and 5 m
    two[~(np.cos(ang) > 0.05)] = np.nan
    q3 = view_quality(pairs(d, c, (two, a00, inc0)), P)
    assert abs(q3["range_spread"] - (5.0 - CX) / (3.5 - CX)) < 1e-6
    r, a0, inc = wall_scan()
    few = np.full_like(r, np.nan)
    idx = np.flatnonzero(np.isfinite(r))
    few[idx[len(idx) // 2: len(idx) // 2 + 5]] = r[idx[len(idx) // 2: len(idx) // 2 + 5]]
    q2 = view_quality(pairs(d, c, (few, a0, inc)), P)
    assert q2["weak"] and q2["usable"] <= 5
    empty = view_quality(pairs(np.full((H, W), np.nan, np.float32), c), P)
    assert empty["usable"] == 0 and empty["weak"] and np.isnan(empty["range_spread"])


def test_deterministic():
    d, c = flat_depth(1.7)
    a, b = pairs(d, c), pairs(d, c)
    assert all(np.array_equal(a[k], b[k]) for k in ("beam", "ratio", "u", "v"))
