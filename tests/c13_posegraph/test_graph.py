import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from d3p.c13_posegraph import GraphWindow, optimize, overlap_points

P = {"sigma_pos_m": 0.05, "sigma_rot_deg": 2.0, "sigma_pt_rel": 0.04, "scale_prior_floor_rel": 0.0, "overlap_step_px": 16, "overlap_max_points": 400, "sigma_slice_m": 0.03, "slice_max_points": 400, "max_nfev": 80, "loss": "soft_l1", "loss_scale": 1.0}


def rot(deg, axis):
    return Rotation.from_rotvec(np.radians(deg) * np.asarray(axis, float) / np.linalg.norm(axis)).as_matrix()


class World:
    """A chain of windows with known Sim(3)s p_map = s R p_model + t, a camera path, and scene points seen by neighbouring windows."""

    def __init__(self, n=4, seed=0, frames=10, spread=1.5):
        r = np.random.default_rng(seed)
        self.r = r
        self.gt = []
        self.robot = []
        for i in range(n):
            s = r.uniform(1.5, 3.5)
            R = rot(r.uniform(-60, 60), [0, 0, 1])
            t = r.uniform(-3, 3, 3)
            x0 = i * spread * 0.7
            pos = np.stack([x0 + np.linspace(0, spread, frames), 0.3 * np.sin(np.linspace(0, 3, frames)) + i * 0.1, np.full(frames, 0.227)], 1)
            yaw = np.radians(10 * i) + 0.05 * np.linspace(0, 1, frames)
            Rr = np.stack([Rotation.from_euler("z", y).as_matrix() for y in yaw])
            c2w = np.tile(np.eye(4), (frames, 1, 1))
            c2w[:, :3, :3], c2w[:, :3, 3] = Rr, pos
            self.gt.append((s, R, t))
            self.robot.append(c2w)
        self.pts = r.uniform([-1, -2, 0], [n * spread, 2, 1.5], (3000, 3))

    def model_c2w(self, i):
        s, R, t = self.gt[i]
        c = self.robot[i].copy()
        c[:, :3, 3] = (c[:, :3, 3] - t) @ R / s                       # R^T (p - t) / s
        c[:, :3, :3] = np.einsum("ji,sjk->sik", R, self.robot[i][:, :3, :3])
        return c

    def to_model(self, i, W, noise_rel=0.0):
        s, R, t = self.gt[i]
        X = (W - t) @ R / s
        return X * (1 + noise_rel * self.r.normal(size=(len(X), 1)))

    def overlaps(self, noise_rel=0.0, outliers=0.0, m=300):
        out = []
        for i in range(len(self.gt) - 1):
            idx = self.r.choice(len(self.pts), m, replace=False)
            W = self.pts[idx]
            Xa, Xb = self.to_model(i, W, noise_rel), self.to_model(i + 1, W, noise_rel)
            bad = self.r.uniform(size=m) < outliers
            Xb = Xb + bad[:, None] * self.r.normal(scale=1.0, size=(m, 3))
            rng = self.r.uniform(1.0, 3.0, m)
            out.append({"a": i, "b": i + 1, "X_a": Xa, "X_b": Xb, "r_a": rng / self.gt[i][0], "r_b": rng / self.gt[i + 1][0]})
        return out

    def windows(self, perturb=True, pos_noise=0.0, rot_noise_deg=0.0, priors=None):
        r = np.random.default_rng(5)
        wins = []
        for i, (s, R, t) in enumerate(self.gt):
            rob = self.robot[i].copy()
            rob[:, :3, 3] += pos_noise * r.normal(size=(len(rob), 3))
            if rot_noise_deg:
                rob[:, :3, :3] = np.einsum("sij,sjk->sik", Rotation.from_rotvec(np.radians(rot_noise_deg) * r.normal(size=(len(rob), 3))).as_matrix(), rob[:, :3, :3])
            init = (s * 1.08, rot(2.0, [0.3, 0.2, 1]) @ R, t + np.array([0.05, -0.04, 0.03])) if perturb else (s, R, t)
            wins.append(GraphWindow(i, self.model_c2w(i), rob, init, None if priors is None else priors[i]))
        return wins


def err(sims, world):
    """Per window: scale error (relative), rotation error (deg), position error of the map points (cm) against the truth."""
    out = []
    for i, (s, R, t) in enumerate(world.gt):
        s1, R1, t1 = sims[i]
        X = world.to_model(i, world.pts[:200])
        out.append((abs(s1 / s - 1), np.degrees(np.linalg.norm(Rotation.from_matrix(R1 @ R.T).as_rotvec())), 100 * np.median(np.linalg.norm((s1 * X @ R1.T + t1) - world.pts[:200], axis=1))))
    return np.array(out)


def init_err(wins, world):
    return err({w.id: w.init for w in wins}, world)


def test_noise_free_recovers_the_truth():
    w = World()
    wins = w.windows()
    res = optimize(wins, w.overlaps(), P)
    e = err(res["sim3"], w)
    assert init_err(wins, w)[:, 0].min() > 0.05                                      # the start really was off
    assert e[:, 0].max() < 2e-3 and e[:, 1].max() < 0.1 and e[:, 2].max() < 0.5
    assert res["cost_after"] < 1e-2 * res["cost_before"]


def test_noisy_robot_poses_do_not_make_it_worse_and_shrink_the_seams():
    w = World()
    wins = w.windows(pos_noise=0.03, rot_noise_deg=0.7)
    ov = w.overlaps(noise_rel=0.01)
    res = optimize(wins, ov, P)
    before, after = init_err(wins, w), err(res["sim3"], w)
    assert after[:, 2].mean() < before[:, 2].mean() and after[:, 0].mean() < before[:, 0].mean()

    def seam(sims):
        return np.median([np.linalg.norm(sims[o["a"]][0] * o["X_a"] @ sims[o["a"]][1].T + sims[o["a"]][2] - (sims[o["b"]][0] * o["X_b"] @ sims[o["b"]][1].T + sims[o["b"]][2]), axis=1).mean() for o in ov])
    assert seam(res["sim3"]) < 0.3 * seam({x.id: x.init for x in wins})


def test_gross_outliers_in_the_overlap_are_ignored():
    w = World()
    wins = w.windows(pos_noise=0.02)
    clean = err(optimize(wins, w.overlaps(), P)["sim3"], w)
    w2 = World()
    dirty = err(optimize(w2.windows(pos_noise=0.02), w2.overlaps(outliers=0.15), P)["sim3"], w2)
    assert dirty[:, 2].mean() < clean[:, 2].mean() + 2.0 and dirty[:, 0].max() < 0.03


def test_scale_prior_pins_a_window_the_poses_cannot_observe():
    w = World(n=2)
    wins = w.windows(perturb=False)
    wins[0].robot_c2w[:, :3, 3] = wins[0].robot_c2w[:, :3, 3].mean(axis=0)               # standing robot: the poses carry no scale information
    wins[0].model_c2w = wins[0].model_c2w.copy()
    wins[0].model_c2w[:, :3, 3] = wins[0].model_c2w[:, :3, 3].mean(axis=0)
    s_true = w.gt[0][0]
    wins[0] = GraphWindow(0, wins[0].model_c2w, wins[0].robot_c2w, (s_true * 1.15, w.gt[0][1], w.gt[0][2]), (s_true, 0.02))
    res = optimize(wins, [], P)
    assert abs(res["sim3"][0][0] / s_true - 1) < 0.02


def test_deterministic():
    w = World()
    a = optimize(w.windows(pos_noise=0.02), w.overlaps(noise_rel=0.01), P)
    w = World()
    b = optimize(w.windows(pos_noise=0.02), w.overlaps(noise_rel=0.01), P)
    assert all(np.array_equal(a["sim3"][i][1], b["sim3"][i][1]) and a["sim3"][i][0] == b["sim3"][i][0] for i in a["sim3"])


def test_per_window_report_fields():
    w = World(n=3)
    res = optimize(w.windows(), w.overlaps(), P)
    assert [r["window"] for r in res["per_window"]] == [0, 1, 2]
    assert all(r["scale_change_pct"] < 0 for r in res["per_window"])                    # the start was 8 % too large


def make_depth(z, shape=(64, 96)):
    return np.full(shape, z, float)


def test_overlap_points_agree_in_metric_space_and_respect_the_range_cut():
    K = np.array([[80.0, 0, 48], [0, 80.0, 32], [0, 0, 1]])
    sa, sb = 2.0, 3.5
    wall = 2.0
    da, db = make_depth(wall / sa), make_depth(wall / sb)
    conf = np.ones((64, 96))
    Xa, Xb, ra, rb = overlap_points(da, conf, K, np.eye(4), 0.5, db, conf, K, np.eye(4), 0.5, sa, sb, step=8)
    assert len(Xa) > 20 and np.allclose(sa * Xa, sb * Xb) and np.allclose(sa * ra, sb * rb) and (sa * ra >= 2.0).all() and (sa * ra < 2.6).all()
    far = overlap_points(make_depth(4.0 / sa), conf, K, np.eye(4), 0.5, make_depth(4.0 / sb), conf, K, np.eye(4), 0.5, sa, sb, step=8)
    assert len(far[0]) == 0
    low = conf.copy()
    low[:, :48] = 0.1
    half = overlap_points(da, low, K, np.eye(4), 0.5, db, conf, K, np.eye(4), 0.5, sa, sb, step=8)
    assert 0 < len(half[0]) < len(Xa)


def test_config_section_is_valid():
    from pathlib import Path
    from d3p.common.config import load_config
    cfg = load_config(Path(__file__).resolve().parents[2] / "configs" / "pipeline.yaml")
    assert cfg["posegraph"]["loss"] in ("soft_l1", "huber", "cauchy", "linear") and cfg["posegraph"]["sigma_pos_m"] > 0


def slice_world(n=4, distort_deg=(0.0, 0.0, 0.0, 0.0), seed=3, m=300):
    """A World plus wall points at the LiDAR height (the slice) seen by every window and a distance field of the true walls; the model points of window i are rotated about
    their centroid by distort_deg[i] about z (a window-specific model error that moves slice and overlap points alike)."""
    from d3p.c12_slice_register import DistanceField
    w = World(n=n, seed=seed)
    r = np.random.default_rng(seed + 10)
    x1 = n * 1.5 * 0.7 + 1.5
    walls = [(np.array([-1.0, -2.0]), np.array([x1, -2.0])), (np.array([-1.0, 2.0]), np.array([x1, 2.0])), (np.array([-1.0, -2.0]), np.array([-1.0, 2.0])), (np.array([x1, -2.0]), np.array([x1, 2.0]))]
    dense = np.vstack([a + r.uniform(0, 1, (4000, 1)) * (b - a) for a, b in walls])
    field = DistanceField(dense, 0.02, 0.30)
    slice_w = []
    for i in range(n):
        a, b = walls[i % 2]
        pts = np.vstack([a + r.uniform(0, 1, (m // 2, 1)) * (b - a), walls[2][0] + r.uniform(0, 1, (m // 2, 1)) * (walls[2][1] - walls[2][0])])
        slice_w.append(np.c_[pts, np.full(len(pts), 0.122)])
    w.field, w.slice_w, w.distort = field, slice_w, distort_deg
    return w


def slice_model_points(w, i):
    X = w.to_model(i, w.slice_w[i])
    c = X.mean(axis=0)
    return c + (X - c) @ rot(w.distort[i], [0, 0, 1]).T


def test_slice_factor_pulls_windows_onto_the_map_walls():
    w = slice_world()
    wins = w.windows(pos_noise=0.04, rot_noise_deg=1.0)
    for i, win in enumerate(wins):
        win.slice_xyz = slice_model_points(w, i)
    ov = w.overlaps(noise_rel=0.01)

    def wall_dist(sims):
        return np.mean([np.median(w.field.lookup((sims[i][0] * wins[i].slice_xyz @ sims[i][1].T + sims[i][2])[:, :2])[0]) for i in range(4)])
    without = optimize(wins, ov, P)
    with_slice = optimize(wins, ov, {**P, "sigma_slice_m": 0.02}, w.field)
    assert wall_dist(with_slice["sim3"]) < 0.5 * wall_dist(without["sim3"])


def test_slice_anchor_limits_the_damage_of_window_specific_model_errors():
    w = slice_world(distort_deg=(1.5, -1.5, 1.0, -1.0))
    wins = w.windows(pos_noise=0.02)
    for i, win in enumerate(wins):
        win.slice_xyz = slice_model_points(w, i)
    ov = w.overlaps()
    for o in ov:                                                                          # the overlap points carry the same window-specific distortions
        for key, i in (("X_a", o["a"]), ("X_b", o["b"])):
            X = o[key]
            c = X.mean(axis=0)
            o[key] = c + (X - c) @ rot(w.distort[i], [0, 0, 1]).T

    def slice_err(sims):
        return np.mean([np.median(np.linalg.norm((sims[i][0] * wins[i].slice_xyz @ sims[i][1].T + sims[i][2]) - w.slice_w[i], axis=1)) for i in range(4)])
    overlap_only = optimize(wins, ov, P)
    anchored = optimize(wins, ov, P, w.field)
    assert slice_err(anchored["sim3"]) < slice_err(overlap_only["sim3"])


def test_config_has_the_slice_factor_keys():
    from pathlib import Path
    from d3p.common.config import load_config
    cfg = load_config(Path(__file__).resolve().parents[2] / "configs" / "pipeline.yaml")
    assert cfg["posegraph"]["sigma_slice_m"] > 0 and cfg["posegraph"]["slice_max_points"] > 0
