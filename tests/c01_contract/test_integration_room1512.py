"""Integration on a real rosbag2 (room_1512, recorded 2026-11-18 15:12, 379 s). The bag has no map->odom, so the transforms of an offline
slam_toolbox run over the same bag are used. Skipped when the data is not present."""

import os

import numpy as np
import pytest

from d3p.c01_contract.extract import extract_recording
from d3p.c01_contract.validate import validate_recording
from d3p.common.config import load_config

CFG = load_config(os.path.join(os.path.dirname(__file__), "..", "..", "configs", "pipeline.yaml"))

IMG, SCN = "/mecanumbot/cam_people_detections/debug_image/compressed", "/mecanumbot/scan"


def find(*cands):
    for c in cands:
        if c and os.path.isdir(os.path.expanduser(c)):
            return os.path.expanduser(c)
    return None


BAG = find(os.environ.get("D3P_ROOM_BAG"), "~/deep3r_replay/room_1512/bag", "data/deep3r_report/data/bags/room_1512")
TFB = find(os.environ.get("D3P_ROOM_TF"), "~/deep3r_replay/room_1512/slam_tf_1512", "data/slamtb/slam_tf_1512")

pytestmark = [pytest.mark.integration, pytest.mark.skipif(not (BAG and TFB), reason="room_1512 data not found")]


@pytest.fixture(scope="module")
def rec():
    return extract_recording(BAG, IMG, SCN, tf_bag=TFB, skip_start=100.0, skip_end=20.0)


def test_real_bag_satisfies_the_contract_without_drops(rec):
    assert validate_recording(rec) == []
    assert rec.meta["images_in_bag"] == 1596 and rec.meta["images_after_trim"] == 691
    assert rec.meta["frames_kept"] == 691 and rec.meta["dropped"] == {"odom": 0, "head": 0, "scan": 0, "map": 0}


def test_image_rate_is_about_7_5_fps_and_meets_the_configured_minimum(rec):
    # the detector's debug image runs at ~7.5 fps (decision 2026-11-18: accepted; a 30 fps recording is optional)
    fps = rec.meta["image_fps_median"]
    assert 7.0 < fps < 8.0
    assert validate_recording(rec, min_image_fps=CFG["contract"]["min_image_fps"]) == []
    assert validate_recording(rec, min_image_fps=25)          # the old 30 fps target would reject it


def test_sector_pairing_removes_the_half_sweep_offset_on_real_data(rec):
    hdr = np.array([f.scan_dt_header for f in rec.frames])
    sec = np.array([f.scan_dt_sector for f in rec.frames])
    assert -0.060 < np.median(hdr) < -0.030            # header stamp is the START of the ~87 ms sweep: ~43 ms early
    assert abs(np.median(sec)) < 0.005                 # the camera-view sector is simultaneous with the image
    assert np.abs(sec).max() < 0.10


def test_neck_stayed_fixed_during_the_recording(rec):
    pitch = [np.degrees(np.arcsin(np.clip(f.T_base_optical[2, 2], -1, 1))) for f in rec.frames]
    assert max(pitch) - min(pitch) < 0.05


def test_the_driver_reports_unusable_range_limits(rec):
    s = rec.frames[0].scan
    assert len(s.ranges) == 198 and abs(np.degrees(s.angle_increment) - 1.81) < 0.01
    assert s.range_min == 0.0 and s.range_max == 100.0        # the driver does not publish the hardware limits: filters must set their own
    assert 150 < np.median([np.isfinite(f.scan.ranges).sum() for f in rec.frames]) < 198
