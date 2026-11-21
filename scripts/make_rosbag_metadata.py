"""Rebuild a rosbag2 metadata.yaml (version 9, sqlite3) from the .db3 itself, for copies whose metadata.yaml was lost or truncated.
usage: make_rosbag_metadata.py <bag_dir_containing_bag_0.db3>"""

import sqlite3
import sys
from pathlib import Path

import yaml

d = Path(sys.argv[1])
db = sorted(d.glob("*.db3"))
if not db:
    raise SystemExit("no .db3 in " + str(d))
con = sqlite3.connect(f"file:{db[0].as_posix()}?mode=ro", uri=True)
topics = con.execute("select id, name, type, serialization_format from topics order by id").fetchall()
counts = dict(con.execute("select topic_id, count(*) from messages group by topic_id").fetchall())
t0, t1 = con.execute("select min(timestamp), max(timestamp) from messages").fetchone()
meta = {"rosbag2_bagfile_information": {
    "version": 9, "storage_identifier": "sqlite3", "duration": {"nanoseconds": int(t1 - t0)},
    "starting_time": {"nanoseconds_since_epoch": int(t0)}, "message_count": int(sum(counts.values())),
    "topics_with_message_count": [{"topic_metadata": {"name": n, "type": t, "serialization_format": f, "offered_qos_profiles": ""}, "message_count": int(counts.get(i, 0))}
                                  for i, n, t, f in topics],
    "compression_format": "", "compression_mode": "", "relative_file_paths": [p.name for p in db],
    "files": [{"path": p.name, "starting_time": {"nanoseconds_since_epoch": int(t0)}, "duration": {"nanoseconds": int(t1 - t0)}, "message_count": int(sum(counts.values()))} for p in db],
    "custom_data": {}, "ros_distro": "humble"}}
(d / "metadata.yaml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
print("wrote", d / "metadata.yaml", "-", meta["rosbag2_bagfile_information"]["message_count"], "messages")
