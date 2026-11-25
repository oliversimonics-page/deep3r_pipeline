import numpy as np
import pytest

from d3p.c06_pose_scale import fit_sim3, mean_rotation, path_length, rotation_angle_deg

S = 32


def rot(axis, deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    ax = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + s * K + (1 - c) * K @ K


def robot_poses(seed=0, extent=1.5, turn_deg=60):
    """Planar-ish camera path with turns: positions on a curve, orientations following the heading, small pitch wobble."""
    r = np.random.default_rng(seed)
    t = np.linspace(0, 1, S)
    pos = np.c_[extent * t * np.cos(2 * t), extent * t * np.sin(2 * t), 0.23 + 0.01 * r.normal(size=S)]
    out = np.tile(np.eye(4), (S, 1, 1))
    for i in range(S):
        out[i, :3, :3] = rot([0, 0, 1], turn_deg * t[i]) @ rot([1, 0, 0], 3 * np.sin(5 * t[i]))
        out[i, :3, 3] = pos[i]
    return out


def to_model(robot, s, R, t):
    """Poses in the model frame such that p_robot = s R p_model + t."""
    m = robot.copy()
    m[:, :3, 3] = (robot[:, :3, 3] - t) @ R / s              # R^T (p - t) / s  (row-vector form)
    m[:, :3, :3] = np.einsum("ji,sjk->sik", R, robot[:, :3, :3])
    return m


@pytest.mark.parametrize("s", [0.3, 1.0, 3.0])
@pytest.mark.parametrize("axis,deg", [([1, 2, 3], 137.0), ([0, 0, 1], 25.0), ([1, 0, 0], 179.0)])
def test_exact_recovery_without_noise(s, axis, deg):
    R, t = rot(axis, deg), np.array([2.0, -1.0, 0.4])
    rb = robot_poses()
    out = fit_sim3(to_model(rb, s, R, t), rb)
    assert out["valid"] and abs(out["s_A"] - s) < 1e-9 * s
    assert np.abs(out["R"] - R).max() < 1e-9 and np.abs(out["t"] - t).max() < 1e-9
    assert out["pos_rms_m"] < 1e-9 and out["rot_residual_deg"].max() < 1e-6


def test_noisy_poses_stay_within_the_proposed_thresholds():
    rng = np.random.default_rng(1)
    for seed in range(20):
        s, R = rng.uniform(0.3, 3.0), rot(rng.normal(size=3), rng.uniform(0, 180))
        rb = robot_poses(seed)
        t = rb[0, :3, 3]                                                           # the model frame is the first camera frame: its origin lies on the path
        m = to_model(rb, s, R, t)
        m[:, :3, 3] *= 1 + 0.003 * rng.normal(size=(S, 1))                       # 0.3 % model depth noise
        m[:, :3, 3] += 0.003 / s * rng.normal(size=(S, 3))                       # few-mm position noise
        for i in range(S):
            m[i, :3, :3] = m[i, :3, :3] @ rot(rng.normal(size=3), 0.4 * abs(rng.normal()))   # ~0.4 deg model rotation noise
        out = fit_sim3(m, rb)
        assert abs(out["s_A"] / s - 1) < 0.005, seed
        assert rotation_angle_deg(out["R"] @ R.T) < 0.5, seed
        assert np.linalg.norm(out["t"] - t) < 0.01, seed


def test_small_spread_is_invalid_and_gives_no_scale():
    rb = robot_poses(extent=0.05)                                                # all camera centres within ~5 cm
    out = fit_sim3(to_model(rb, 2.0, rot([0, 0, 1], 30), np.zeros(3)), rb)
    assert not out["valid"] and out["s_A"] is None and out["T"] is None and "spread" in out["reason"]


def test_spread_gate_boundary():
    rb = robot_poses(extent=1.5)
    sp = fit_sim3(rb, rb)["spread_m"]
    assert fit_sim3(rb, rb, min_spread=sp * 0.99)["valid"] and not fit_sim3(rb, rb, min_spread=sp * 1.01)["valid"]


def test_standing_robot_is_never_scaled():
    rb = np.tile(np.eye(4), (S, 1, 1))
    rb[:, :3, :3] = [rot([0, 0, 1], 1.0 * i) for i in range(S)]                  # only turning in place
    assert fit_sim3(rb, rb)["s_A"] is None


def test_circular_mean_of_known_angles():
    mean = mean_rotation([rot([0, 0, 1], a) for a in (170.0, -170.0)])           # wraps around 180
    assert abs(abs(rotation_angle_deg(mean)) - 180.0) < 1e-6
    assert abs(rotation_angle_deg(mean_rotation([rot([0, 0, 1], a) for a in (10.0, 20.0, 30.0)])) - 20.0) < 1e-9


def test_rotation_residual_exposes_a_bad_frame():
    rb = robot_poses()
    m = to_model(rb, 1.5, rot([0, 0, 1], 40), np.zeros(3))
    m[7, :3, :3] = m[7, :3, :3] @ rot([0, 1, 0], 15)
    out = fit_sim3(m, rb)
    assert np.argmax(out["rot_residual_deg"]) == 7 and out["rot_residual_deg"][7] > 10


def test_planar_option_ignores_height_differences():
    rb = robot_poses()
    m = to_model(rb, 2.0, np.eye(3), np.zeros(3))
    m[:, 2, 3] += np.linspace(0, 1, S)                                           # model drifts upward: not fittable by a planar-motion robot
    full, planar = fit_sim3(m, rb), fit_sim3(m, rb, planar=True)
    assert abs(planar["s_A"] - 2.0) < abs(full["s_A"] - 2.0) + 1e-12 and abs(planar["s_A"] - 2.0) < 0.05


def test_path_ratio_is_robot_over_model_length():
    rb = robot_poses()
    out = fit_sim3(to_model(rb, 2.5, np.eye(3), np.zeros(3)), rb)
    assert abs(out["path_ratio"] - 2.5) < 1e-9 and abs(path_length(rb[:, :3, 3]) - out["path_ratio"] * path_length(to_model(rb, 2.5, np.eye(3), np.zeros(3))[:, :3, 3])) < 1e-9


def test_deterministic():
    rb = robot_poses()
    m = to_model(rb, 1.2, rot([1, 1, 0], 50), np.ones(3))
    a, b = fit_sim3(m, rb), fit_sim3(m, rb)
    assert np.array_equal(a["T"], b["T"]) and a["s_A"] == b["s_A"]


def noisy_window(noise_m, extent=1.5, seed=0):
    rb = robot_poses(seed, extent=extent)
    m = to_model(rb, 2.0, np.eye(3), np.zeros(3))
    r = np.random.default_rng(seed + 1)
    rb2 = rb.copy()
    rb2[:, :3, 3] += noise_m * r.normal(size=(S, 3))
    return m, rb2


def test_sigma_rel_is_zero_without_noise_and_grows_with_noise_and_shrinks_with_extent():
    m, rb = noisy_window(0.0)
    assert fit_sim3(m, rb)["sigma_rel"] < 1e-9
    s_low, s_high = (fit_sim3(*noisy_window(n))["sigma_rel"] for n in (0.01, 0.04))
    assert s_high > 3 * s_low
    assert fit_sim3(*noisy_window(0.03, extent=0.5))["sigma_rel"] > 2 * fit_sim3(*noisy_window(0.03, extent=2.0))["sigma_rel"]


def test_sigma_rel_predicts_the_actual_scale_error():
    errs, preds = [], []
    for seed in range(40):
        m, rb = noisy_window(0.03, extent=0.6, seed=seed)
        f = fit_sim3(m, rb)
        errs.append(abs(f["s_A"] / 2.0 - 1))
        preds.append(f["sigma_rel"])
    assert 0.5 < np.sqrt(np.mean(np.square(errs))) / np.mean(preds) < 2.0          # the standard error is the right order of magnitude


def test_sigma_gate_invalidates_a_noisy_window_and_keeps_the_scale_only_for_diagnostics():
    m, rb = noisy_window(0.05, extent=0.5)
    out = fit_sim3(m, rb, max_sigma_rel=0.04)
    assert not out["valid"] and out["s_A"] is None and out["T"] is None and "standard error" in out["reason"] and out["s_A_unvalidated"] > 0
    assert fit_sim3(m, rb)["valid"]                                                # gate off by default
    good = fit_sim3(*noisy_window(0.005, extent=1.5), max_sigma_rel=0.04)
    assert good["valid"] and good["sigma_rel"] < 0.04
