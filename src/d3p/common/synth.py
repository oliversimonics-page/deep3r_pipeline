"""Deterministic synthetic worlds for unit tests: the correct answer is known by construction."""

import numpy as np


def rng(seed):
    return np.random.default_rng(seed)


def trajectory(kind, n, seed=0, step=0.05, noise=0.0):
    """Planar robot path as an (n, 3) array of (x, y, yaw). kinds: line, spin, stop_go, loop."""
    r = rng(seed)
    t = np.arange(n)
    if kind == "line":
        x, y, yaw = t * step, np.zeros(n), np.zeros(n)
    elif kind == "spin":
        x, y, yaw = np.zeros(n), np.zeros(n), t * np.deg2rad(2.0)
    elif kind == "stop_go":
        moving = (t // 10) % 2 == 0
        x = np.cumsum(np.where(moving, step, 0.0))
        y, yaw = np.zeros(n), np.zeros(n)
    elif kind == "loop":
        a = 2 * np.pi * t / n
        x, y = 2.2 * np.cos(a), 1.4 * np.sin(a)
        yaw = np.arctan2(np.gradient(y), np.gradient(x))
    else:
        raise ValueError(f"unknown trajectory kind: {kind}")
    return np.stack([x, y, yaw], axis=1) + noise * r.normal(size=(n, 3))
