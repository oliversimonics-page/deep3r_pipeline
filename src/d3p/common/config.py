"""Strict configuration loading: unknown keys, missing keys and wrong types are errors, never silently ignored."""

import hashlib
import json
from pathlib import Path

import yaml

SCHEMA = {
    "version": int,
    "project": {"name": str},
    "contract": {"min_image_fps": float},
    "windowing": {"window": int, "overlap": int, "min_spread_m": float, "keyframe_min_dist_m": float, "keyframe_min_yaw_deg": float},
    "geometry": {
        "hfov_deg": float, "vfov_deg": float, "image_width": int, "image_height": int,
        "lidar_height_m": float, "camera_height_m": float,
        "camera_delta_pitch_deg": float, "camera_delta_roll_deg": float,
    },
    "scale_pose": {"min_spread_m": float, "max_sigma_rel": float},
    "stripe": {"min_range_m": float, "max_range_m": float, "edge_rel_grad": float, "edge_dilate_px": int, "conf_quantile": float, "margin_px": int,
               "min_pairs_view": int, "min_pairs_window": int, "min_views_window": int, "mad_gate": float, "min_inlier_fraction": float, "max_se_rel": float,
               "narrow_spread": float, "bootstrap_n": int},
    "placement": {"conf_quantile": float, "max_point_range_m": float, "min_point_range_m": float},
    "selector": {"tau_rel": float, "hysteresis_rel": float, "floor_a_rel": float, "floor_b_rel": float, "disagree_choice": str, "max_held": int, "held_sigma_add_rel": float},
    "posegraph": {"sigma_pos_m": float, "sigma_rot_deg": float, "sigma_pt_rel": float, "scale_prior_floor_rel": float, "overlap_step_px": int, "overlap_max_points": int, "sigma_slice_m": float, "slice_max_points": int, "max_nfev": int, "loss": str, "loss_scale": float},
    "slice_register": {"map_max_range_m": float, "field_res_m": float, "field_max_dist_m": float, "slab_half_m": float, "sigma_theta_deg": float, "sigma_t_m": float, "fit_scale": bool, "sigma_scale_rel": float,
                       "iterations": int, "min_points": int, "min_inlier_fraction": float, "max_rms_m": float, "max_theta_deg": float, "max_shift_m": float, "max_scale_rel": float},
    "evaluation": {"slab_half_m": float, "min_range_m": float, "tolerance": float, "floor_tol_m": float, "bootstrap_n": int},
}


class ConfigError(ValueError):
    pass


def _check(node, schema, path):
    if isinstance(schema, dict):
        if not isinstance(node, dict):
            raise ConfigError(f"{path or '<root>'}: expected a mapping, got {type(node).__name__}")
        missing = sorted(set(schema) - set(node))
        unknown = sorted(set(node) - set(schema))
        if missing:
            raise ConfigError(f"{path or '<root>'}: missing keys {missing}")
        if unknown:
            raise ConfigError(f"{path or '<root>'}: unknown keys {unknown}")
        for key, sub in schema.items():
            _check(node[key], sub, f"{path}.{key}" if path else key)
        return
    ok = isinstance(node, schema) and not isinstance(node, bool) if schema in (int, float) else isinstance(node, schema)
    if schema is float and isinstance(node, int) and not isinstance(node, bool):
        ok = True
    if not ok:
        raise ConfigError(f"{path}: expected {schema.__name__}, got {type(node).__name__} ({node!r})")


def validate(cfg, schema=SCHEMA):
    _check(cfg, schema, "")
    return cfg


def load_config(path, schema=SCHEMA):
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    return validate(cfg, schema)


def config_hash(cfg):
    """Stable hash of a configuration, independent of key order and of 1 vs 1.0."""
    def norm(x):
        if isinstance(x, dict):
            return {k: norm(v) for k, v in sorted(x.items())}
        if isinstance(x, bool):
            return x
        if isinstance(x, (int, float)):
            return float(x)
        return x
    return hashlib.sha256(json.dumps(norm(cfg), sort_keys=True).encode()).hexdigest()[:16]
