"""ROS 2 node: publishes the C270's MJPG frames (1280x720, 30 fps) as sensor_msgs/CompressedImage without decoding or re-encoding.

header.stamp = the driver capture time (CLOCK_MONOTONIC from the kernel buffer timestamp, mapped to the wall clock); the bag's own receive time
is the arrival time, so the transport latency stays recoverable. Run (ROS sourced):  python3 camera_capture_node.py --ros-args -p exposure_100us:=300
"""

import statistics
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage

import v4l2util as v


class CaptureNode(Node):
    def __init__(self):
        super().__init__("d3p_camera_capture")
        p = self.declare_parameter
        self.dev = p("device", "/dev/video0").value
        self.w, self.h, self.fps = int(p("width", 1280).value), int(p("height", 720).value), int(p("fps", 30).value)
        self.frame_id = p("frame_id", "mecanumbot/camera_rgb_optical_frame").value
        exposure = int(p("exposure_100us", 300).value)
        self.pub = self.create_publisher(CompressedImage, p("topic", "/mecanumbot/camera/image/compressed").value, 60)
        self.get_logger().info(f"V4L2 controls after setting: {v.set_manual_exposure(self.dev, exposure)}")
        self.n, self.t_last, self.gaps, self.lat, self.bad = 0, None, [], [], 0
        self.t_report = time.time()
        self.pipe, self.loop = v.start_jpeg_source(self.dev, self.w, self.h, self.fps, self.on_frame)
        self.get_logger().info(f"capturing MJPG {self.w}x{self.h} @ {self.fps} fps from {self.dev}")

    def on_frame(self, data, cap_ns, arrival_ns):
        if data[:2] != b"\xff\xd8":
            self.bad += 1
            return
        msg = CompressedImage()
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(int(cap_ns), 1_000_000_000)
        msg.header.frame_id = self.frame_id
        msg.format = "jpeg"
        msg.data = data
        self.pub.publish(msg)
        self.n += 1
        t = cap_ns * 1e-9
        if self.t_last is not None:
            self.gaps.append(t - self.t_last)
        self.t_last = t
        self.lat.append((arrival_ns - cap_ns) * 1e-6)
        if time.time() - self.t_report >= 5.0 and self.gaps:
            g = self.gaps[-150:]
            self.get_logger().info(f"frames={self.n} fps={1 / statistics.mean(g):.2f} gap_ms median={statistics.median(g) * 1000:.1f} max={max(g) * 1000:.1f} "
                                   f"arrival-capture ms median={statistics.median(self.lat[-150:]):.1f} bad={self.bad}")
            self.t_report = time.time()


def main():
    rclpy.init()
    node = CaptureNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        from gi.repository import Gst
        node.pipe.set_state(Gst.State.NULL)
        node.loop.quit()
        node.get_logger().info(f"stopped after {node.n} frames")
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
