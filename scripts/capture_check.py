"""Check a capture session: neck (head_joint from joint_states -> board ticks), commanded rotation speed, odometry yaw rate, image rate.
usage: capture_check.py <bag_dir> [...]"""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from d3p.c01_contract.extract import read_bag  # noqa: E402
LEVEL, P0, TICK = 600, np.radians(27.5), np.radians(0.29)   # head_joint = P0 + (ticks - LEVEL) * TICK   (sensorproc node)
for bag in sys.argv[1:]:
    d, miss = read_bag(bag, ["/mecanumbot/joint_states", "/cmd_vel", "/mecanumbot/odom", "/mecanumbot/camera/image/compressed"])
    js = d["/mecanumbot/joint_states"]
    names = list(js[0][1].name); k = [i for i, n in enumerate(names) if "head" in n][0]
    ticks = np.array([LEVEL + (m.position[k] - P0) / TICK for _, m in js])
    cv = d["/cmd_vel"]; wz = np.array([m.angular.z for _, m in cv]); vx = np.array([np.hypot(m.linear.x, m.linear.y) for _, m in cv])
    od = d["/mecanumbot/odom"]; ot = np.array([t for t, _ in od]) * 1e-9
    q = np.array([[m.pose.pose.orientation.z, m.pose.pose.orientation.w] for _, m in od]); yaw = np.unwrap(2 * np.arctan2(q[:, 0], q[:, 1]))
    sm = max(1, int(0.5 / np.median(np.diff(ot)))); rate = np.degrees((yaw[sm:] - yaw[:-sm]) / (ot[sm:] - ot[:-sm]))
    it = np.array([t for t, _ in d["/mecanumbot/camera/image/compressed"]]) * 1e-9
    print(f"{Path(bag).parent.name}: neck ticks min {ticks.min():.1f} max {ticks.max():.1f} (first {ticks[0]:.1f}, last {ticks[-1]:.1f}) | "
          f"cmd_vel |wz| max {np.abs(wz).max():.3f} rad/s ({np.degrees(np.abs(wz).max()):.1f} deg/s), lin max {vx.max():.3f} m/s | "
          f"odom yaw rate (0.5 s) p95 {np.percentile(np.abs(rate), 95):.1f} max {np.abs(rate).max():.1f} deg/s | image fps {(len(it)-1)/(it[-1]-it[0]):.2f}, max gap {1000*np.diff(it).max():.0f} ms")
