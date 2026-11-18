"""Write a synthetic rosbag2 with a known robot path, so the extractor can be tested against the exact answer."""

from pathlib import Path

import numpy as np

from ..common import se3

T0 = 1_700_000_000.0
OPTICAL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])   # optical z = forward (x), x = right (-y), y = down (-z)
HEAD_IN_BASE = se3.make(np.eye(3), [0.05, 0.0, 0.20])
STATIC = {
    ("mecanumbot/base_footprint", "mecanumbot/base_link"): se3.make(np.eye(3), [0.0, 0.0, 0.01]),
    ("mecanumbot/head_link", "mecanumbot/camera_link"): se3.make(np.eye(3), [0.02, 0.0, 0.01]),
    ("mecanumbot/camera_link", "mecanumbot/camera_rgb_frame"): np.eye(4),
    ("mecanumbot/camera_rgb_frame", "mecanumbot/camera_rgb_optical_frame"): se3.make(OPTICAL),
}


def pose_at(t, v=(0.2, 0.1), yaw_rate=0.3):
    """Ground-truth base pose (odom->base_footprint) at time t seconds since T0: straight line, constant turn rate."""
    yaw = yaw_rate * t
    return se3.make(se3.quat_to_mat(0, 0, np.sin(yaw / 2), np.cos(yaw / 2)), [v[0] * t, v[1] * t, 0.0])


def expected_T_base_optical():
    chain = list(STATIC)[1:]
    m = HEAD_IN_BASE.copy()
    for k in chain:
        m = m @ STATIC[k]
    return m


def _msgs(ts):
    T = ts.types
    return T


def write_synthetic_bag(path, duration=30.0, img_rate=10.0, img_phase=0.0, scan_rate=10.0, scan_phase=0.0, tf_rate=20.0,
                        with_map_odom=True, with_head=True, map_odom_only=False, scan_time=0.09, n_beams=201):
    from rosbags.rosbag2 import Writer
    from rosbags.typesys import Stores, get_typestore
    ts = get_typestore(Stores.ROS2_HUMBLE)
    T = ts.types
    Header, Time = T["std_msgs/msg/Header"], T["builtin_interfaces/msg/Time"]
    Transform, Vec, Quat, TS, TFM = (T["geometry_msgs/msg/Transform"], T["geometry_msgs/msg/Vector3"],
                                     T["geometry_msgs/msg/Quaternion"], T["geometry_msgs/msg/TransformStamped"], T["tf2_msgs/msg/TFMessage"])

    def hdr(t, frame):
        sec = int(np.floor(t))
        return Header(stamp=Time(sec=sec, nanosec=int(round((t - sec) * 1e9))), frame_id=frame)

    def tstamped(t, parent, child, m):
        q = se3.mat_to_quat(m[:3, :3])
        return TS(header=hdr(t, parent), child_frame_id=child,
                  transform=Transform(translation=Vec(x=float(m[0, 3]), y=float(m[1, 3]), z=float(m[2, 3])),
                                      rotation=Quat(x=float(q[0]), y=float(q[1]), z=float(q[2]), w=float(q[3]))))

    path = Path(path)
    with Writer(path, version=9) as w:
        tf = w.add_connection("/tf", "tf2_msgs/msg/TFMessage", typestore=ts)
        tfs = w.add_connection("/tf_static", "tf2_msgs/msg/TFMessage", typestore=ts)
        img = w.add_connection("/mecanumbot/cam/image/compressed", "sensor_msgs/msg/CompressedImage", typestore=ts)
        scn = w.add_connection("/mecanumbot/scan", "sensor_msgs/msg/LaserScan", typestore=ts)

        def put(conn, t, msg, msgtype):
            w.write(conn, int(round((T0 + t) * 1e9)), ts.serialize_cdr(msg, msgtype))

        if not map_odom_only:
            statics = [tstamped(T0, p, c, m) for (p, c), m in STATIC.items()]
            put(tfs, 0.0, TFM(transforms=statics), "tf2_msgs/msg/TFMessage")
        for k in range(int(duration * tf_rate) + 1):
            t = k / tf_rate
            tr = []
            if with_map_odom or map_odom_only:
                tr.append(tstamped(T0 + t, "map", "mecanumbot/odom", np.eye(4)))
            if not map_odom_only:
                tr.append(tstamped(T0 + t, "mecanumbot/odom", "mecanumbot/base_footprint", pose_at(t)))
                if with_head:
                    tr.append(tstamped(T0 + t, "mecanumbot/base_link", "mecanumbot/head_link", HEAD_IN_BASE))
            put(tf, t, TFM(transforms=tr), "tf2_msgs/msg/TFMessage")
        if not map_odom_only:
            for k in range(int(duration * img_rate)):
                t = img_phase + k / img_rate
                data = np.frombuffer(b"\xff\xd8" + k.to_bytes(4, "big") + b"\xff\xd9", dtype=np.uint8)
                put(img, t, T["sensor_msgs/msg/CompressedImage"](header=hdr(T0 + t, "cam"), format="jpeg", data=data),
                    "sensor_msgs/msg/CompressedImage")
            inc = 2 * np.pi / n_beams
            for k in range(int(duration * scan_rate)):
                t = scan_phase + k / scan_rate
                msg = T["sensor_msgs/msg/LaserScan"](
                    header=hdr(T0 + t, "base_scan"), angle_min=float(-np.pi), angle_max=float(np.pi - inc), angle_increment=float(inc),
                    time_increment=float(scan_time / n_beams), scan_time=float(scan_time), range_min=0.16, range_max=8.0,
                    ranges=np.full(n_beams, 3.0, dtype=np.float32), intensities=np.zeros(0, dtype=np.float32))
                put(scn, t, msg, "sensor_msgs/msg/LaserScan")
    return path
