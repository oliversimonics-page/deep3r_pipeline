"""Integration: the five 2026-11-04 recordings (frames extracted by the old script) must satisfy the C1 contract.
Skipped when the data is not present (e.g. on a laptop); on nipg1 it lives in ~/deep3r_replay/frames."""

import glob
import os

import numpy as np
import pytest

from d3p.c01_contract.legacy import from_legacy_npz
from d3p.c01_contract.validate import validate_recording
from d3p.common.config import load_config

CFG = load_config(os.path.join(os.path.dirname(__file__), "..", "..", "configs", "pipeline.yaml"))

FRAMES = os.environ.get("D3P_FRAMES", os.path.expanduser("~/deep3r_replay/frames"))
FILES = sorted(glob.glob(os.path.join(FRAMES, "rosbag2_*.npz")))
PINNED = {"10_45_33": 405, "10_46_44": 828, "10_53_19": 1009, "10_55_49": 673, "10_57_41": 587}   # frame counts of the earlier extraction

pytestmark = [pytest.mark.integration, pytest.mark.skipif(len(FILES) != 5, reason="legacy recordings not found")]


@pytest.fixture(scope="module")
def recordings():
    return {os.path.basename(p)[-12:-4]: from_legacy_npz(p) for p in FILES}


def test_every_recording_satisfies_the_contract(recordings):
    for name, rec in recordings.items():
        assert validate_recording(rec) == [], name


def test_frame_counts_match_the_earlier_extraction(recordings):
    assert {k: len(v.frames) for k, v in recordings.items()} == PINNED


def test_image_rate_meets_the_configured_minimum(recordings):
    for name, rec in recordings.items():
        assert validate_recording(rec, min_image_fps=CFG["contract"]["min_image_fps"]) == [], name


def test_scan_time_offsets_stay_within_the_old_limit(recordings):
    worst = {k: float(np.max(np.abs([f.scan_dt_header for f in v.frames]))) for k, v in recordings.items()}
    assert max(worst.values()) <= 0.10, worst


def test_the_camera_ran_at_about_seven_fps(recordings):
    for name, rec in recordings.items():
        fps = 1.0 / np.median(np.diff([f.t for f in rec.frames]))
        assert 6.5 < fps < 7.6, (name, fps)       # YUYV 7.5 fps nominal; the measured value is the evidence for the MJPG fix
