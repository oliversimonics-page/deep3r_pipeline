import numpy as np
import pytest

pytest.importorskip("rosbags")

from d3p.common import se3
from d3p.c01_contract.contract import Scan
from d3p.c01_contract.extract import ExtractionError, extract_recording, scan_sector_time
from d3p.c01_contract.synth_bag import T0, expected_T_base_optical, pose_at, write_synthetic_bag
from d3p.c01_contract.validate import validate_recording

IMG, SCN = "/mecanumbot/cam/image/compressed", "/mecanumbot/scan"


@pytest.fixture(scope="module")
def bag(tmp_path_factory):
    return write_synthetic_bag(tmp_path_factory.mktemp("bag") / "synth", duration=30.0, img_phase=0.013)


def test_extracted_recording_satisfies_the_contract(bag):
    rec = extract_recording(bag, IMG, SCN)
    assert validate_recording(rec) == []
    assert len(rec.frames) == rec.meta["frames_kept"] == rec.meta["images_in_bag"] == 300
    assert rec.meta["dropped"] == {"odom": 0, "head": 0, "scan": 0, "map": 0}
    assert abs(rec.meta["image_fps_median"] - 10.0) < 1e-3     # stamps are ns-rounded floats near 1.7e9 s


def test_robot_pose_is_the_exact_interpolated_ground_truth(bag):
    rec = extract_recording(bag, IMG, SCN)
    static = se3.make(np.eye(3), [0, 0, 0.01])                  # base_footprint -> base_link
    errs = [np.abs(f.T_map_base - pose_at(f.t - T0) @ static).max() for f in rec.frames]
    assert max(errs) < 1e-6                                     # images fall between the 20 Hz TF samples: interpolation is exact here


def test_camera_pose_in_base_equals_the_static_chain(bag):
    rec = extract_recording(bag, IMG, SCN)
    assert np.allclose(rec.frames[0].T_base_optical, expected_T_base_optical(), atol=1e-9)


def test_trimming_keeps_exactly_the_expected_frames(tmp_path):
    bag = write_synthetic_bag(tmp_path / "b", duration=30.0, img_rate=10.0, img_phase=0.0)
    rec = extract_recording(bag, IMG, SCN, skip_start=5.0, skip_end=3.0)
    # images at 0.0 .. 29.9 s; kept: 5.0 <= t <= 26.9  ->  k = 50..269  (220 images)
    assert rec.meta["images_in_bag"] == 300 and rec.meta["images_after_trim"] == 220
    assert len(rec.frames) == 220
    assert abs((rec.frames[0].t - T0) - 5.0) < 1e-6 and abs((rec.frames[-1].t - T0) - 26.9) < 1e-6


def test_missing_map_to_odom_is_a_clear_error_and_tf_bag_fixes_it(tmp_path):
    main = write_synthetic_bag(tmp_path / "main", with_map_odom=False)
    with pytest.raises(ExtractionError, match="map->odom"):
        extract_recording(main, IMG, SCN)
    slam = write_synthetic_bag(tmp_path / "slam", map_odom_only=True)
    rec = extract_recording(main, IMG, SCN, tf_bag=slam)
    assert len(rec.frames) > 250


def test_missing_head_link_is_a_clear_error(tmp_path):
    bag = write_synthetic_bag(tmp_path / "b", with_head=False)
    with pytest.raises(ExtractionError, match="head_link"):
        extract_recording(bag, IMG, SCN)


def test_sector_time_is_the_middle_of_the_sweep_for_a_forward_camera():
    n = 201
    inc = 2 * np.pi / n
    s = Scan(t_header=100.0, angle_min=-np.pi, angle_increment=inc, range_min=0.1, range_max=8.0,
             ranges=np.full(n, 3.0, np.float32), time_increment=0.09 / n, scan_time=0.09)
    assert abs(scan_sector_time(s, 0.0, np.deg2rad(47.7)) - (100.0 + 0.045)) < 1e-3
    s_nofields = Scan(100.0, -np.pi, inc, 0.1, 8.0, np.full(n, 3.0, np.float32), 0.0, 0.0)
    assert abs(scan_sector_time(s_nofields, 0.0, 0.8) - 100.0) < 1e-9      # driver left the time fields empty -> header time


def test_sector_pairing_differs_from_header_pairing_when_it_matters(tmp_path):
    # scans on 0.0, 0.1, ...; images on 0.06, 0.16, ... : the nearest *header* is the next sweep, but the camera-view sector of the previous one is closer
    bag = write_synthetic_bag(tmp_path / "b", img_phase=0.06, scan_phase=0.0)
    sec = extract_recording(bag, IMG, SCN, pairing="sector")
    hdr = extract_recording(bag, IMG, SCN, pairing="header")
    a, b = sec.frames[20], hdr.frames[20]
    assert abs(b.scan.t_header - a.scan.t_header - 0.1) < 1e-6          # header pairing took the next sweep
    assert abs(a.scan_dt_sector) < 0.02 and abs(b.scan_dt_sector) > 0.07
    assert abs(a.scan_dt_header + 0.06) < 1e-6


def test_wrong_pairing_name_is_rejected(bag):
    with pytest.raises(ValueError):
        extract_recording(bag, IMG, SCN, pairing="nearest")


def test_identity_map_option_uses_odom_poses_when_no_slam_ran(tmp_path):
    bag = write_synthetic_bag(tmp_path / "b", with_map_odom=False)
    rec = extract_recording(bag, IMG, SCN, identity_map=True)
    static = se3.make(np.eye(3), [0, 0, 0.01])
    assert len(rec.frames) == 300 and rec.meta["map_frame"] == "odom (identity)"
    assert max(np.abs(f.T_map_base - pose_at(f.t - T0) @ static).max() for f in rec.frames) < 1e-6
    with pytest.raises(ExtractionError, match="map->odom"):
        extract_recording(bag, IMG, SCN)                       # still an error unless asked for
