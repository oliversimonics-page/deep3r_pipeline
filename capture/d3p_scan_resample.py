"""Republish /mecanumbot/scan with exactly 200 beams over [0, 2pi): the LDS-02 gives 197-202 beams per sweep and slam_toolbox (Karto) rejects every scan whose
beam count differs from the first one. Nearest-neighbour resampling (no interpolation across range jumps); header, ranges' units and timing fields are kept.
Runs in the isolated SLAM domain only (see d3p_slam_run.sh)."""
import math

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

N = 200


class Resample(Node):
    def __init__(self):
        super().__init__("d3p_scan_resample")
        self.pub = self.create_publisher(LaserScan, "/mecanumbot/scan_200", qos_profile_sensor_data)
        self.create_subscription(LaserScan, "/mecanumbot/scan", self.cb, qos_profile_sensor_data)

    def cb(self, m):
        n = len(m.ranges)
        if n < 100 or m.angle_increment <= 0:
            return
        out = LaserScan()
        out.header = m.header
        out.angle_min, out.angle_increment = 0.0, 2 * math.pi / N
        out.angle_max = out.angle_increment * (N - 1)
        out.time_increment, out.scan_time = m.scan_time / N if m.scan_time > 0 else 0.0, m.scan_time
        out.range_min, out.range_max = m.range_min, m.range_max
        r = []
        for k in range(N):
            i = round(((k * out.angle_increment - m.angle_min) % (2 * math.pi)) / m.angle_increment)
            r.append(m.ranges[min(max(i, 0), n - 1)] if i < n else float("inf"))
        out.ranges = r
        self.pub.publish(out)


rclpy.init()
rclpy.spin(Resample())
