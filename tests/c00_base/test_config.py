import copy
from pathlib import Path

import pytest
import yaml

from d3p.common.config import SCHEMA, ConfigError, config_hash, load_config, validate

CFG = Path(__file__).resolve().parents[2] / "configs" / "pipeline.yaml"


def test_real_config_loads():
    cfg = load_config(CFG)
    assert cfg["windowing"]["window"] == 32 and cfg["windowing"]["overlap"] == 8


def test_missing_key_is_an_error():
    cfg = load_config(CFG)
    del cfg["windowing"]["overlap"]
    with pytest.raises(ConfigError, match="missing keys"):
        validate(cfg)


def test_unknown_key_is_an_error():
    cfg = load_config(CFG)
    cfg["windowing"]["windw"] = 32          # typo must not be silently ignored
    with pytest.raises(ConfigError, match="unknown keys"):
        validate(cfg)


def test_wrong_type_is_an_error():
    cfg = load_config(CFG)
    cfg["windowing"]["window"] = "32"
    with pytest.raises(ConfigError, match="expected int"):
        validate(cfg)
    cfg = load_config(CFG)
    cfg["windowing"]["window"] = True       # bool is not an int here
    with pytest.raises(ConfigError, match="expected int"):
        validate(cfg)


def test_int_is_accepted_where_float_is_expected():
    cfg = load_config(CFG)
    cfg["windowing"]["min_spread_m"] = 1
    validate(cfg)


def test_hash_ignores_key_order_and_int_vs_float():
    a = load_config(CFG)
    b = copy.deepcopy(a)
    b["windowing"] = dict(reversed(list(b["windowing"].items())))
    b["windowing"]["min_spread_m"] = float(b["windowing"]["min_spread_m"])
    assert config_hash(a) == config_hash(b)
    b["windowing"]["window"] = 33
    assert config_hash(a) != config_hash(b)


def test_schema_covers_exactly_the_config_file():
    raw = yaml.safe_load(CFG.read_text(encoding="utf-8"))

    def keys(d, prefix=""):
        out = set()
        for k, v in d.items():
            out |= keys(v, f"{prefix}{k}.") if isinstance(v, dict) else {f"{prefix}{k}"}
        return out
    assert keys(raw) == keys(SCHEMA)
