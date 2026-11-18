import copy

import numpy as np
import pytest

from d3p.common import se3
from d3p.c01_contract.contract import CameraInfo, Frame, Recording, Scan
from d3p.c01_contract.legacy import from_legacy_npz
from d3p.c01_contract.validate import validate_recording


def good_scan(t=0.0):
    n = 201
    return Scan(t_header=t, angle_min=-np.pi, angle_increment=2 * np.pi / n, range_min=0.16, range_max=8.0,
                ranges=np.full(n, 3.0, np.float32), time_increment=0.09 / n, scan_time=0.09)


def good_frame(i):
    return Frame(index=i, t=1.0 + 0.1 * i, jpg=b"\xff\xd8abc\xff\xd9", T_map_base=np.eye(4), T_base_optical=np.eye(4),
                 scan=good_scan(1.0 + 0.1 * i), scan_dt_header=0.0, scan_dt_sector=0.045)


def good_recording(n=5):
    return Recording(frames=[good_frame(i) for i in range(n)],
                     camera=CameraInfo(1280, 720, np.array([[1450.0, 0, 640], [0, 1450.0, 360], [0, 0, 1]]), np.zeros(5)))


def test_good_recording_is_valid():
    assert validate_recording(good_recording()) == []


def defect(name):
    r = good_recording()
    f = r.frames[2]
    if name == "empty":
        r = Recording(frames=[])
    elif name == "time_not_increasing":
        f.t = r.frames[1].t
    elif name == "index":
        f.index = 7
    elif name == "nan_pose":
        f.T_map_base = f.T_map_base.copy(); f.T_map_base[0, 3] = np.nan
    elif name == "not_orthonormal":
        f.T_base_optical = f.T_base_optical.copy(); f.T_base_optical[:3, :3] *= 1.1
    elif name == "mirrored":
        f.T_base_optical = f.T_base_optical.copy(); f.T_base_optical[0, 0] = -1
    elif name == "bad_bottom_row":
        f.T_map_base = f.T_map_base.copy(); f.T_map_base[3, 3] = 2
    elif name == "empty_jpg":
        f.jpg = b""
    elif name == "truncated_jpg":
        f.jpg = b"\xff\xd8abc"
    elif name == "scan_increment":
        f.scan.angle_increment = 0.0
    elif name == "scan_inf":
        f.scan.ranges = f.scan.ranges.copy(); f.scan.ranges[3] = np.inf
    elif name == "scan_dt_big":
        f.scan_dt_header = 0.25
    elif name == "bad_K":
        r.camera.K = np.zeros((3, 3))
    return r


@pytest.mark.parametrize("name,needle", [
    ("empty", "no frames"), ("time_not_increasing", "strictly increasing"), ("index", "index"),
    ("nan_pose", "NaN"), ("not_orthonormal", "orthonormal"), ("mirrored", "orthonormal"), ("bad_bottom_row", "bottom row"),
    ("empty_jpg", "empty"), ("truncated_jpg", "JPEG"), ("scan_increment", "angle_increment"), ("scan_inf", "inf"),
    ("scan_dt_big", "exceeds"), ("bad_K", "invalid K")])
def test_each_defect_is_reported(name, needle):
    problems = validate_recording(defect(name))
    assert problems and any(needle in p for p in problems), problems


def test_sector_time_can_be_required():
    r = good_recording()
    r.frames[1].scan_dt_sector = float("nan")
    assert validate_recording(r) == []
    assert any("sector" in p for p in validate_recording(r, require_sector=True))


def test_beam_times_fall_back_when_the_driver_leaves_fields_empty():
    s = good_scan(10.0)
    assert np.isclose(s.beam_times()[-1], 10.0 + 0.09 * 200 / 201)
    s.time_increment = 0.0
    assert np.isclose(s.beam_times()[-1], 10.0 + 0.09 * 200 / 201)          # from scan_time / n
    s.scan_time = 0.0
    assert np.all(s.beam_times() == 10.0)                                    # last resort: header time


def test_legacy_npz_loads_into_a_valid_recording(tmp_path):
    n, nb = 6, 201
    jpg = np.empty(n, dtype=object)
    for i in range(n):
        jpg[i] = np.frombuffer(b"\xff\xd8" + bytes([i]) + b"\xff\xd9", dtype=np.uint8)
    bearings = np.linspace(-np.pi, np.pi, nb, endpoint=False).astype(np.float32)
    p = tmp_path / "old.npz"
    np.savez(p, t=1.0 + 0.2 * np.arange(n), jpg=jpg, base=np.array([[0.1 * i, 0.0, 0.0, 0.05 * i] for i in range(n)]),
             t_bo=np.stack([se3.make(np.eye(3), [0, 0, 0.2])] * n), scan_r=np.full((n, nb), 2.0, np.float32),
             scan_b=np.tile(bearings, (n, 1)), scan_dt=np.full(n, 0.03))
    rec = from_legacy_npz(p)
    assert validate_recording(rec) == [] and len(rec.frames) == n
    assert np.isclose(se3.yaw_of(rec.frames[3].T_map_base), 0.15) and np.isclose(rec.frames[3].T_map_base[0, 3], 0.3)
    assert np.isclose(rec.frames[0].scan.angle_increment, 2 * np.pi / nb, atol=1e-6)


def test_image_rate_requirement_for_new_recordings():
    r = good_recording()                                    # 10 Hz
    assert validate_recording(r) == []                      # no requirement by default (legacy recordings)
    assert validate_recording(r, min_image_fps=8) == []
    problems = validate_recording(r, min_image_fps=25)
    assert problems and "below the required 25" in problems[0]


def test_image_rate_check_needs_more_than_one_frame():
    r = Recording(frames=[good_frame(0)])
    assert validate_recording(r, min_image_fps=25) == []
