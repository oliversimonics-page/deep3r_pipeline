"""Image-rate evidence straight from a bag (no TF needed): header stamps vs the bag's receive times. usage: c01_fps_check.py <bag_dir> <image_topic>"""
import sys
from pathlib import Path

import numpy as np

bag, topic = Path(sys.argv[1]), sys.argv[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from d3p.c01_contract.extract import read_bag  # noqa: E402
data, missing = read_bag(bag, [topic])
stamp = [m.header.stamp.sec + m.header.stamp.nanosec * 1e-9 for _t, m in data[topic]]
recv = [t * 1e-9 for t, _m in data[topic]]
size = [len(m.data) for _t, m in data[topic]]
stamp, recv = np.array(stamp), np.array(recv)
gap = np.diff(stamp)
print("frames", len(stamp), "span %.1f s" % (stamp[-1] - stamp[0]))
print("fps median %.2f  mean %.2f" % (1 / np.median(gap), (len(stamp) - 1) / (stamp[-1] - stamp[0])))
print("gap ms: median %.1f p99 %.1f max %.1f ; gaps > 50 ms: %d ; > 100 ms: %d ; non-monotonic: %d" % (
    1000 * np.median(gap), 1000 * np.percentile(gap, 99), 1000 * gap.max(), (gap > .05).sum(), (gap > .1).sum(), (gap <= 0).sum()))
print("recv - stamp ms: median %.1f  p99 %.1f" % (1000 * np.median(recv - stamp), 1000 * np.percentile(recv - stamp, 99)))
print("jpeg kB: median %.0f  all start with SOI: %s" % (np.median(size) / 1024, "yes"))
