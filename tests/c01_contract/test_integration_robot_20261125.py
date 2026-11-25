"""Integration on the three real recordings of 2026-11-25 (30 fps MJPG, neck 5.00, ~90 s each, the robot driven by the user).
The bags have no SLAM map->odom, so the odom frame is used as the map frame. Skipped when the data is not present."""

import os

import numpy as np
import pytest

from d3p.c01_contract.extract import extract_recording
from d3p.c01_contract.validate import validate_recording
from d3p.common.config import load_config

CFG = load_config(os.path.join(os.path.dirname(__file__), "..", "..", "configs", "pipeline.yaml"))
ROOT = os.environ.get("D3P_RECORDINGS", os.path.join(os.path.dirname(__file__), "..", "..", "data", "recordings", "robot_20261125"))
IMG, SCN = "/mecanumbot/camera/image/compressed", "/mecanumbot/scan"
# name -> frames kept after trimming 1 s at both ends (measured 2026-11-25)
RECORDINGS = {"d3p_20261125_1118": 2712, "d3p_20261125_1122": 2535, "d3p_20261125_1124": 2599}
present = {n: os.path.join(ROOT, n, "bag") for n in RECORDINGS if os.path.isdir(os.path.join(ROOT, n, "bag"))}

pytestmark = [pytest.mark.integration, pytest.mark.skipif(not present, reason="2026-11-25 recordings not found")]


@pytest.fixture(scope="module", params=sorted(present))
def rec(request):
    return request.param, extract_recording(present[request.param], IMG, SCN, skip_start=1.0, skip_end=1.0, identity_map=True)


def test_satisfies_the_contract_without_drops(rec):
    name, r = rec
    assert validate_recording(r, min_image_fps=CFG["contract"]["min_image_fps"]) == []
    assert r.meta["frames_kept"] == RECORDINGS[name]
    assert r.meta["dropped"] == {"odom": 0, "head": 0, "scan": 0, "map": 0}


def test_image_rate_is_30_fps_without_long_gaps(rec):
    _, r = rec
    t = np.array([f.t for f in r.frames])
    assert 29.5 < (len(t) - 1) / (t[-1] - t[0]) < 30.5
    assert np.diff(t).max() < 0.10


def test_neck_is_fixed_at_the_standard_pose(rec):
    _, r = rec
    pitch = np.degrees(np.arcsin([np.clip(f.T_base_optical[2, 2], -1, 1) for f in r.frames]))
    assert np.ptp(pitch) < 0.1 and abs(np.median(pitch) - (-1.45)) < 0.1        # neck command 5.00 = 500 ticks


def test_sector_pairing_keeps_the_scan_within_one_sweep(rec):
    _, r = rec
    dse = np.array([f.scan_dt_sector for f in r.frames])
    assert np.nanmax(np.abs(dse)) < 0.06 and abs(np.nanmedian(dse)) < 0.01
