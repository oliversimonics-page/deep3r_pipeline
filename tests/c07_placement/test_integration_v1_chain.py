"""Regression of the v1 chain on the real recordings against the golden reference (datasets/golden_v1_2026-11-25.json): window validity, window scales and the exact
cloud digest. Needs data/recordings, data/windows, data/c05 (VGGT-Omega output) and data/slam (slam_toolbox TF bags); skipped when they are not present.
A deliberate change of the chain (poses, gates, filters, windowing, model) must update the golden file and DECISIONS.md."""

import json
import os
from pathlib import Path

import pytest
import yaml

from d3p.c01_contract.extract import extract_recording
from d3p.c07_placement.chain import build_recording_cloud, cloud_digest
from d3p.common.config import load_config

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("D3P_DATA", ROOT / "data"))
GOLD = json.load(open(ROOT / "datasets" / "golden_v1_2026-11-25.json"))
CFG = load_config(ROOT / "configs" / "pipeline.yaml")
NAMES = sorted(GOLD["recordings"])


def have(name):
    return all(p.exists() for p in (DATA / "recordings" / "robot_20261125" / name / "bag", DATA / "windows" / name / "windows.json", DATA / "c05" / name, DATA / "slam" / ("slam_tf_" + name[-4:])))


pytestmark = [pytest.mark.integration, pytest.mark.skipif(not any(have(n) for n in NAMES), reason="v1 chain data not found")]


@pytest.mark.parametrize("name", NAMES)
def test_chain_reproduces_the_golden_reference(name):
    if not have(name):
        pytest.skip(f"{name} data not found")
    d = yaml.safe_load(open(ROOT / "datasets" / "robot_20261125_camera.yaml"))["pooled"]
    meta = json.load(open(DATA / "windows" / name / "windows.json"))
    rec = extract_recording(str(DATA / "recordings" / "robot_20261125" / name / "bag"), "/mecanumbot/camera/image/compressed", "/mecanumbot/scan",
                            tf_bag=str(DATA / "slam" / ("slam_tf_" + name[-4:])), skip_start=1.0, skip_end=1.0)
    built = build_recording_cloud(rec, meta["windows"], DATA / "c05", name, CFG, (d["camera_delta_pitch_deg"], d["camera_delta_roll_deg"]))
    g = GOLD["recordings"][name]
    assert [(w["window"], w["valid"]) for w in built["windows"]] == [(w["window"], w["valid"]) for w in g["windows"]]
    for got, want in zip(built["windows"], g["windows"]):
        if want["valid"]:
            assert abs(got["s_A"] - want["s_A"]) < 1e-3, (name, want["window"])
    assert len(built["points"]) == g["points"]
    assert cloud_digest(built["points"], built["frame"]) == g["cloud_sha"]


def test_golden_file_is_consistent_with_the_documented_gates():
    assert GOLD["config"]["scale_pose"]["max_sigma_rel"] == CFG["scale_pose"]["max_sigma_rel"]
    assert GOLD["config"]["placement"] == CFG["placement"]
    assert sum(g["windows_total"] for g in GOLD["recordings"].values()) == 32 and sum(g["valid_windows"] for g in GOLD["recordings"].values()) == 30
