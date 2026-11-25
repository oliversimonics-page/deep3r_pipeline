"""Save the next fresh camera frame as an unmodified JPEG and report its sharpness. usage: d3p_calib_shot.py <dir> <number>"""
import sys
import time

import cv2
import numpy as np
import rclpy
from sensor_msgs.msg import CompressedImage

out, n = sys.argv[1], int(sys.argv[2])
rclpy.init()
node = rclpy.create_node("d3p_calib_shot")
got = []
t0 = time.time()
node.create_subscription(CompressedImage, "/mecanumbot/camera/image/compressed", lambda m: got.append(m), 10)
while time.time() - t0 < 4 and len(got) < 3:                 # skip the first frames: they may predate the Enter press
    rclpy.spin_once(node, timeout_sec=0.1)
if len(got) < 3:
    print("no fresh frame received (is the camera node running?)")
    sys.exit(1)
data = bytes(got[-1].data)
path = f"{out}/shot_{n:02d}.jpg"
open(path, "wb").write(data)
g = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
lap = cv2.Laplacian(g, cv2.CV_64F).var()
print(f"saved {path}  ({g.shape[1]}x{g.shape[0]}, sharpness {lap:.0f}{'  <- looks blurry, retake' if lap < 40 else ''})")
node.destroy_node()
rclpy.shutdown()
