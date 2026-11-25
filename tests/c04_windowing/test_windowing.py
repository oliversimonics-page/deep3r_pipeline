import json

import numpy as np

from d3p.c01_contract.contract import Frame
from d3p.c04_windowing import build_windows, select_keyframes, spread, window_starts
from d3p.common import se3
from d3p.common.synth import trajectory


def frames_of(traj, optical_offset=0.0):
    class S:  # scan is not used by C4
        pass
    out = []
    for i, (x, y, yaw) in enumerate(traj):
        T = se3.make(np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]), [x, y, 0.0])
        out.append(Frame(i, i / 30.0, b"", T, se3.make(np.eye(3), [optical_offset, 0, 0.23]), S(), 0.0, 0.0))
    return out


def test_line_gives_one_keyframe_per_min_dist():
    t = trajectory("line", 200, step=0.01)                   # 1.99 m long, 0.01 m per frame
    k = select_keyframes(t[:, :2], t[:, 2], min_dist=0.05, min_yaw_deg=3.0)
    assert len(k) == 1 + 199 // 5 and np.all(np.diff(k) == 5)


def test_standing_still_gives_only_the_first_keyframe():
    xy = np.zeros((100, 2))
    assert list(select_keyframes(xy, np.zeros(100))) == [0]


def test_spin_in_place_gives_one_keyframe_per_min_yaw():
    t = trajectory("spin", 180)                              # 2 deg per frame, 358 deg in total
    k = select_keyframes(t[:, :2], t[:, 2], min_dist=0.05, min_yaw_deg=3.0)
    assert np.all(np.diff(k) == 2) and len(k) == 90          # 4 deg crossed at every second frame (2 deg is below 3 deg)


def test_yaw_wraparound_is_handled():
    yaw = np.deg2rad(np.array([178.0, 179.5, -179.5, -178.0, -176.0]))
    k = select_keyframes(np.zeros((5, 2)), yaw, min_yaw_deg=3.0)
    assert list(k) == [0, 3]                                 # 178 -> -178 is 4 deg, not 356


def test_stop_go_keyframes_only_while_moving():
    t = trajectory("stop_go", 200, step=0.05)
    k = select_keyframes(t[:, :2], t[:, 2], min_dist=0.05, min_yaw_deg=3.0)
    moving = (np.arange(200) // 10) % 2 == 0
    assert all(moving[i] for i in k[1:])


def test_uniform_step_ignores_motion():
    assert list(select_keyframes(np.zeros((10, 2)), np.zeros(10), uniform_step=4)) == [0, 4, 8]


def test_overlap_is_exactly_8_and_no_window_is_short():
    starts, tails = window_starts(100, 32, 8)                # regular starts 0, 24, 48, 72 would end at 104 > 100: 0, 24, 48 then tail
    assert starts == [0, 24, 48, 68] and tails == [False, False, False, True]
    for a, b, tail in zip(starts, starts[1:], tails[1:]):
        if not tail:
            assert a + 32 - b == 8


def test_exact_fit_has_no_tail_and_short_input_has_no_window():
    assert window_starts(56, 32, 8) == ([0, 24], [False, False])
    assert window_starts(31, 32, 8) == ([], [])
    assert window_starts(32, 32, 8) == ([0], [False])


def test_every_keyframe_is_covered_by_some_window():
    for n in (32, 40, 55, 56, 57, 100, 123):
        starts, _ = window_starts(n, 32, 8)
        covered = set()
        for s in starts:
            covered |= set(range(s, s + 32))
        assert covered == set(range(n))


def test_spread_is_the_diameter():
    assert abs(spread([[0, 0, 0], [0.3, 0, 0], [0.1, 0.4, 0]]) - np.hypot(0.2, 0.4)) < 1e-12   # the farthest pair is (0.3,0)-(0.1,0.4)
    assert spread([[1, 1, 1]]) == 0.0


def test_pose_scale_validity_flag_follows_the_spread_gate():
    moving = build_windows(frames_of(trajectory("line", 700, step=0.01)))
    standing = build_windows(frames_of(np.zeros((700, 3))))
    assert len(standing["windows"]) == 0                     # a standing robot yields a single keyframe: no window at all
    assert all(w["pose_scale_valid"] for w in moving["windows"])
    slow = build_windows(frames_of(trajectory("line", 2000, step=0.0016)), min_dist=0.001)   # 32 keyframes over ~1.6 mm each: spread 0.05 m
    assert slow["windows"] and not any(w["pose_scale_valid"] for w in slow["windows"])


def test_output_is_deterministic_byte_for_byte():
    fr = frames_of(trajectory("loop", 1500, noise=0.0))
    a = json.dumps(build_windows(fr), sort_keys=True)
    b = json.dumps(build_windows(fr), sort_keys=True)
    assert a == b and len(a) > 100
