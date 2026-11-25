"""C1 extractor: rosbag2 -> Recording (the contract). Reads bags without ROS installed (uses `rosbags`).

Improvements over the 2026-11 script: poses are *interpolated* to the image stamp (the old one took the nearest sample),
the LiDAR sweep is paired by the time of the sector inside the camera view (not the header stamp), every drop is counted.
"""

import bisect
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..common import se3
from .contract import CameraInfo, Frame, Recording, Scan


class ExtractionError(RuntimeError):
    pass


@dataclass
class FrameNames:
    ns: str = "mecanumbot/"
    map: str = "map"
    odom: str = "odom"
    base_footprint: str = "base_footprint"
    base_link: str = "base_link"
    head_link: str = "head_link"
    camera_chain: tuple = ("camera_link", "camera_rgb_frame", "camera_rgb_optical_frame")


class Track:
    """Time-stamped transforms of one parent->child edge, interpolated on lookup."""

    def __init__(self):
        self.t, self.m = [], []

    def add(self, t, m):
        self.t.append(t)
        self.m.append(m)

    def finish(self):
        order = np.argsort(self.t, kind="stable")
        self.t = [self.t[i] for i in order]
        self.m = [self.m[i] for i in order]

    def at(self, t, max_gap, max_dt):
        if not self.t:
            return None
        i = bisect.bisect_left(self.t, t)
        lo, hi = i - 1, i
        if 0 <= lo and hi < len(self.t) and self.t[hi] - self.t[lo] <= max_gap:
            f = (t - self.t[lo]) / max(self.t[hi] - self.t[lo], 1e-12)
            return se3.interpolate(self.m[lo], self.m[hi], f)
        best = min((j for j in (lo, hi) if 0 <= j < len(self.t)), key=lambda j: abs(self.t[j] - t))
        return self.m[best] if abs(self.t[best] - t) <= max_dt else None


def stamp(h):
    return h.stamp.sec + h.stamp.nanosec * 1e-9


def tf_to_mat(tr):
    r, p = tr.rotation, tr.translation
    return se3.make(se3.quat_to_mat(r.x, r.y, r.z, r.w), [p.x, p.y, p.z])


def scan_sector_time(scan, cam_heading, hfov):
    """Mean time of the beams that fall inside the camera's horizontal field of view (NaN if none do).

    The scan angles are taken in the robot base frame (the LDS-02 is mounted without rotation, URDF base_scan)."""
    sel = np.abs(se3.wrap_pi(scan.beam_angles() - cam_heading)) <= hfov / 2
    return float(scan.beam_times()[sel].mean()) if sel.any() else float("nan")


def _scan_from_msg(msg):
    rng = np.asarray(msg.ranges, dtype=np.float32).copy()
    rng[~np.isfinite(rng) | (rng < msg.range_min) | (rng > msg.range_max)] = np.nan
    return Scan(t_header=stamp(msg.header), angle_min=float(msg.angle_min), angle_increment=float(msg.angle_increment),
                range_min=float(msg.range_min), range_max=float(msg.range_max), ranges=rng,
                time_increment=float(msg.time_increment), scan_time=float(msg.scan_time))


def read_bag(bag, topics, typestore=None):
    """Read the given topics of a rosbag2 (sqlite3). Reads the .db3 directly, so a missing or truncated metadata.yaml does not matter.
    Returns ({topic: [(receive_time_ns, message), ...]}, [topics that are not in the bag])."""
    import sqlite3
    from rosbags.typesys import Stores, get_typestore
    ts = typestore or get_typestore(Stores.ROS2_HUMBLE)
    bag = Path(bag)
    files = [bag] if bag.suffix == ".db3" else sorted(bag.glob("*.db3"))
    if not files:
        raise ExtractionError(f"no .db3 file in {bag}")
    out = {t: [] for t in topics}
    present = set()
    for f in files:
        con = sqlite3.connect(f"file:{f.as_posix()}?mode=ro", uri=True)
        known = {n: (i, t) for i, n, t in con.execute("select id, name, type from topics")}
        for name in topics:
            if name not in known:
                continue
            present.add(name)
            tid, mtype = known[name]
            for t_ns, data in con.execute("select timestamp, data from messages where topic_id = ? order by timestamp", (tid,)):
                out[name].append((t_ns, ts.deserialize_cdr(bytes(data), mtype)))
        con.close()
    return out, sorted(set(topics) - present)


def extract_recording(bag, image_topic, scan_topic, names=None, tf_bag=None, camera_info_topic=None,
                      skip_start=0.0, skip_end=0.0, pairing="sector", max_scan_dt=0.10, max_odom_dt=0.10,
                      camera_hfov_deg=50.2, identity_map=False):
    """identity_map: when the bag has no map->odom (no SLAM was running), treat the odom frame as the map frame (poses are then odom-frame poses)."""
    if pairing not in ("sector", "header"):
        raise ValueError("pairing must be 'sector' or 'header'")
    n = names or FrameNames()
    topics = ["/tf", "/tf_static", image_topic, scan_topic] + ([camera_info_topic] if camera_info_topic else [])
    data, missing = read_bag(bag, topics)
    for need in (image_topic, scan_topic):
        if need in missing or not data[need]:
            raise ExtractionError(f"topic {need} has no messages in {bag}")
    tracks, static = {}, {}
    for topic in ("/tf", "/tf_static"):
        for _t, msg in data[topic]:
            for tr in msg.transforms:
                key = (tr.header.frame_id.lstrip("/"), tr.child_frame_id.lstrip("/"))
                m = tf_to_mat(tr.transform)
                if topic == "/tf_static":
                    static[key] = m
                else:
                    tracks.setdefault(key, Track()).add(stamp(tr.header), m)
    if tf_bag:
        tdata, _ = read_bag(tf_bag, ["/tf"])
        for _t, msg in tdata["/tf"]:
            for tr in msg.transforms:
                key = (tr.header.frame_id.lstrip("/"), tr.child_frame_id.lstrip("/"))
                if key == (n.map, n.ns + n.odom):
                    tracks.setdefault(key, Track()).add(stamp(tr.header), tf_to_mat(tr.transform))
    for tr in tracks.values():
        tr.finish()

    k_map_odom = (n.map, n.ns + n.odom)
    k_odom_fp = (n.ns + n.odom, n.ns + n.base_footprint)
    k_fp_base = (n.ns + n.base_footprint, n.ns + n.base_link)
    k_base_head = (n.ns + n.base_link, n.ns + n.head_link)
    use_identity = identity_map and k_map_odom not in tracks
    for need, what in ((k_map_odom, "map->odom (supply it with tf_bag from a SLAM run, or pass identity_map=True)"), (k_odom_fp, "odom->base_footprint"),
                       (k_base_head, "base_link->head_link")):
        if need not in tracks and not (use_identity and need == k_map_odom):
            raise ExtractionError(f"missing transform {need[0]} -> {need[1]}: {what}")
    if k_fp_base not in static:
        raise ExtractionError(f"missing static transform {k_fp_base[0]} -> {k_fp_base[1]}")
    chain = (n.ns + n.head_link,) + tuple(n.ns + c for c in n.camera_chain)
    head_opt = np.eye(4)
    for a, b in zip(chain[:-1], chain[1:]):
        if (a, b) not in static:
            raise ExtractionError(f"missing static transform {a} -> {b}")
        head_opt = head_opt @ static[(a, b)]

    images = sorted(((stamp(m.header), bytes(m.data)) for _t, m in data[image_topic]), key=lambda x: x[0])
    scans = sorted((_scan_from_msg(m) for _t, m in data[scan_topic]), key=lambda s: s.t_header)
    heads = [s.t_header for s in scans]
    n_all = len(images)
    t_first, t_last = images[0][0], images[-1][0]
    images = [im for im in images if t_first + skip_start <= im[0] <= t_last - skip_end]
    hfov = np.deg2rad(camera_hfov_deg)

    frames, dropped = [], {"odom": 0, "head": 0, "scan": 0, "map": 0}
    for t, jpg in images:
        of = tracks[k_odom_fp].at(t, 0.5, max_odom_dt)
        if of is None:
            dropped["odom"] += 1
            continue
        mo = np.eye(4) if use_identity else tracks[k_map_odom].at(t, 2.0, 1.0)
        if mo is None:
            dropped["map"] += 1
            continue
        bh = tracks[k_base_head].at(t, 0.5, max_odom_dt)
        if bh is None:
            dropped["head"] += 1
            continue
        T_base_optical = bh @ head_opt
        heading = float(np.arctan2(T_base_optical[1, 2], T_base_optical[0, 2]))
        i = bisect.bisect_left(heads, t)
        cand = [j for j in range(i - 3, i + 3) if 0 <= j < len(scans)]
        if not cand:
            dropped["scan"] += 1
            continue
        sec = {j: scan_sector_time(scans[j], heading, hfov) - t for j in cand}
        hdr = {j: heads[j] - t for j in cand}
        if pairing == "sector" and any(np.isfinite(v) for v in sec.values()):
            j = min((j for j in cand if np.isfinite(sec[j])), key=lambda j: abs(sec[j]))
            ok = abs(sec[j]) <= max_scan_dt
        else:
            j = min(cand, key=lambda j: abs(hdr[j]))
            ok = abs(hdr[j]) <= max_scan_dt
        if not ok:
            dropped["scan"] += 1
            continue
        frames.append(Frame(index=len(frames), t=t, jpg=jpg, T_map_base=mo @ of @ static[k_fp_base],
                            T_base_optical=T_base_optical, scan=scans[j], scan_dt_header=hdr[j], scan_dt_sector=sec[j]))

    camera = None
    if camera_info_topic and data.get(camera_info_topic):
        ci = data[camera_info_topic][0][1]
        camera = CameraInfo(width=int(ci.width), height=int(ci.height), K=np.asarray(ci.k, float).reshape(3, 3),
                            dist=np.asarray(ci.d, float))
    dts = np.diff([f.t for f in frames]) if len(frames) > 1 else np.array([np.nan])
    meta = {"source": str(bag), "format": "rosbag2", "pairing": pairing, "skip_start": skip_start, "skip_end": skip_end,
            "map_frame": "odom (identity)" if use_identity else "map (from map->odom)", "images_in_bag": n_all, "images_after_trim": len(images), "frames_kept": len(frames), "dropped": dropped,
            "image_fps_median": float(1.0 / np.median(dts)) if len(frames) > 1 else float("nan"),
            "scans_in_bag": len(scans)}
    return Recording(frames=frames, camera=camera, meta=meta)
