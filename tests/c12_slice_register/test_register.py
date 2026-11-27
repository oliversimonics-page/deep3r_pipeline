from pathlib import Path

import numpy as np
import pytest

from d3p.c12_slice_register import DistanceField, apply_registration, register_slice
from d3p.common.config import load_config

P = load_config(Path(__file__).resolve().parents[2] / "configs" / "pipeline.yaml")["slice_register"]
RNG = np.random.default_rng(0)
CORNERS = [np.array(c, float) for c in ([0, 0], [4, 0], [4, 3], [0, 3])]


def wall(a, b, n, noise=0.005, rng=RNG):
    t = rng.uniform(0, 1, n)[:, None]
    return a + t * (b - a) + noise * rng.normal(size=(n, 2))


def room(n_per_m, noise, rng=RNG):
    return np.vstack([wall(CORNERS[i], CORNERS[(i + 1) % 4], int(n_per_m * np.linalg.norm(CORNERS[(i + 1) % 4] - CORNERS[i])), noise, rng) for i in range(4)])


def misplace(xy, theta_deg, t, s=1.0):
    th = np.radians(theta_deg)
    c = xy.mean(axis=0)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return c + s * (xy - c) @ R.T + t


@pytest.fixture(scope="module")
def field():
    return DistanceField(room(1000, 0.005, np.random.default_rng(1)), P["field_res_m"], P["field_max_dist_m"])


def test_distance_field_values(field):
    d, g = field.lookup(np.array([[2.0, 0.10], [2.0, 1.5], [10.0, 10.0]]))
    assert d[0] == pytest.approx(0.10, abs=0.01) and d[1] == pytest.approx(P["field_max_dist_m"]) and d[2] == P["field_max_dist_m"]
    assert g[0, 1] == pytest.approx(1.0, abs=0.1) and np.allclose(g[2], 0.0)          # the gradient points away from the wall; zero outside the grid


def test_converges_from_a_random_misplacement(field):
    rng = np.random.default_rng(2)
    for _ in range(5):
        sl = room(300, 0.01, rng)
        th, t = rng.uniform(-3, 3), rng.uniform(-0.06, 0.06, 2)
        r = register_slice(misplace(sl, th, t), field, P)
        assert r["accepted"] and r["rms_after_m"] < 0.6 * r["rms_before_m"] and r["rms_after_m"] < 0.02
        assert r["inlier_fraction_after"] >= r["inlier_fraction_before"]


def test_applying_the_registration_moves_the_points_onto_the_walls(field):
    sl = room(300, 0.01, np.random.default_rng(3))
    bad = misplace(sl, 2.0, np.array([0.04, -0.03]))
    r = register_slice(bad, field, P)
    pts3 = np.c_[bad, np.full(len(bad), 0.122)]
    out = apply_registration(pts3, r, 0.122)
    d_before, _ = field.lookup(bad)
    d_after, _ = field.lookup(out[:, :2])
    assert np.median(d_after) < 0.5 * np.median(d_before) and np.allclose(out[:, 2], 0.122)


def test_one_wall_leaves_the_direction_along_the_wall_alone(field):
    one = wall(np.array([0.5, 0.0]), np.array([3.5, 0.0]), 600, 0.01, np.random.default_rng(4))
    r = register_slice(misplace(one, 0.0, np.array([0.03, 0.04])), field, P)
    assert abs(r["shift_m"][1]) > 0.01                                                 # the shift normal to the wall is recovered (partly: the prior holds it back)
    assert abs(r["shift_m"][0]) < 0.01                                                 # along the wall nothing constrains it: stays at the prior mean
    assert r["condition"] > 1000                                                       # and the poor constraint is reported


def inside_band(n, rng):
    """Furniture: points 5-20 cm inside the walls."""
    side, t, off = rng.integers(0, 4, n), rng.uniform(0, 1, n), rng.uniform(0.05, 0.20, n)
    out = np.zeros((n, 2))
    out[side == 0] = np.c_[4 * t[side == 0], off[side == 0]]
    out[side == 1] = np.c_[4 - off[side == 1], 3 * t[side == 1]]
    out[side == 2] = np.c_[4 * t[side == 2], 3 - off[side == 2]]
    out[side == 3] = np.c_[off[side == 3], 3 * t[side == 3]]
    return out


def test_free_scale_is_pulled_by_furniture_the_fixed_scale_is_not(field):
    rng = np.random.default_rng(5)
    sl = np.vstack([room(70, 0.01, rng), inside_band(1650, rng)])
    loose = {**P, "max_scale_rel": 1.0, "min_inlier_fraction": 0.0, "max_rms_m": 1.0}
    free = register_slice(sl, field, {**loose, "fit_scale": True, "sigma_scale_rel": 10.0})
    fixed = register_slice(sl, field, {**loose, "fit_scale": False})
    assert abs(free["scale_change_rel"]) > 0.02 and abs(fixed["scale_change_rel"]) < 1e-9


def test_unrelated_points_are_rejected(field):
    r = register_slice(np.random.default_rng(6).uniform([0, 0], [4, 3], (900, 2)), field, P)
    assert not r["accepted"] and "inlier" in r["reason"]


def test_too_few_points_and_a_misplacement_beyond_the_capture_range_are_rejected(field):
    assert "slice points" in register_slice(room(10, 0.01), field, P)["reason"]
    sl = room(300, 0.01, np.random.default_rng(7))
    r = register_slice(misplace(sl, 0.0, np.array([0.45, 0.45])), field, P)
    assert not r["accepted"]


def test_limits_on_the_change_reject_a_registration():
    f = DistanceField(room(1000, 0.005, np.random.default_rng(8)), P["field_res_m"], P["field_max_dist_m"])
    sl = room(300, 0.01, np.random.default_rng(9))
    r = register_slice(misplace(sl, 0.0, np.array([0.06, 0.0])), f, {**P, "sigma_t_m": 10.0, "max_shift_m": 0.02})
    assert not r["accepted"] and "shift" in r["reason"]


def test_a_rejected_registration_leaves_the_points_unchanged(field):
    pts = np.c_[np.random.default_rng(10).uniform([0, 0], [4, 3], (100, 2)), np.full(100, 0.122)]
    r = register_slice(pts[:, :2], field, P)
    assert not r["accepted"] and np.array_equal(apply_registration(pts, r, 0.122), pts)


def test_deterministic(field):
    sl = misplace(room(300, 0.01, np.random.default_rng(11)), 1.5, np.array([0.03, 0.02]))
    a, b = register_slice(sl, field, P), register_slice(sl, field, P)
    assert a["theta_deg"] == b["theta_deg"] and np.array_equal(a["shift_m"], b["shift_m"])


def test_config_section_is_valid():
    assert P["fit_scale"] is False and P["sigma_theta_deg"] > 0 and P["max_shift_m"] > 0
