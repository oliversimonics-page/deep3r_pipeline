#!/bin/bash
# Read-only snapshot of everything that defines a recording session on the robot. Run:  ssh robot-lan 'bash -s' < session_info.sh > session_info.txt
source /opt/ros/humble/setup.bash 2>/dev/null
source ~/mecanumbot_ws/install/setup.bash 2>/dev/null
export ROS_DOMAIN_ID=19 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
sec() { echo; echo "===== $1 ====="; }

sec "time / host"
date -u +%FT%TZ; date; uptime; hostname; uname -a
cat /etc/nv_tegra_release 2>/dev/null | head -1
nvpmodel -q 2>/dev/null | head -3
timedatectl 2>/dev/null | head -8
(chronyc tracking 2>/dev/null | head -8) || true

sec "disk"
df -h ~ | tail -1; ls -d ~/bags/* 2>/dev/null | tail -5

sec "usb devices"
lsusb 2>/dev/null

sec "software: git state of the robot repositories"
for d in ~/mecanumbot_ws/src/*/ ~/mecanumbot_ws/src/*/*/; do
  [ -d "$d/.git" ] || continue
  echo "$d  $(git -C "$d" rev-parse --short=12 HEAD 2>/dev/null)  branch=$(git -C "$d" rev-parse --abbrev-ref HEAD 2>/dev/null)  dirty_files=$(git -C "$d" status --porcelain 2>/dev/null | wc -l)"
done
echo "ros: $(ls /opt/ros)  distro=$ROS_DISTRO"
dpkg -l 2>/dev/null | grep -E "ros-humble-(slam-toolbox|navigation2|rosbag2) |ros-humble-rmw-cyclonedds-cpp|python3-opencv|gstreamer1.0-plugins-good " | awk '{print $2, $3}'

sec "ros graph"
ros2 node list 2>/dev/null
echo; ros2 topic list -t 2>/dev/null | grep -E "mecanumbot|/tf|/map|/cmd|scan|odom|imu|camera|image" | head -60

sec "ros parameters (key nodes)"
for n in /mecanumbot/ld08_driver_node /mecanumbot/mecanumbot_joy_node /mecanumbot/mecanumbot_sensorproc_node /mecanumbot/mecanumbot_io_node; do
  echo "--- $n"; timeout 12 ros2 param dump $n 2>/dev/null | head -80
done

sec "state: opencr_state (neck/gripper/wheel positions), batteries"
timeout 8 ros2 topic echo --once /mecanumbot/opencr_state 2>/dev/null | head -40
timeout 5 ros2 topic echo --once /mecanumbot/orin_battery_state 2>/dev/null | head -12
timeout 5 ros2 topic echo --once /mecanumbot/cr_battery_state 2>/dev/null | head -12

sec "tf_static (full snapshot)"
timeout 8 ros2 topic echo --once /tf_static 2>/dev/null | grep -E "frame_id|child_frame_id|x:|y:|z:|w:" | paste -sd' ' | sed 's/frame_id/\nframe_id/g' | head -40

sec "one LiDAR scan header (no ranges)"
python3 - <<'PY' 2>/dev/null
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan, Imu
rclpy.init(); n = rclpy.create_node("d3p_probe")
got = {}
n.create_subscription(LaserScan, "/mecanumbot/scan", lambda m: got.setdefault("scan", m), qos_profile_sensor_data)
n.create_subscription(Imu, "/mecanumbot/imu", lambda m: got.setdefault("imu", m), qos_profile_sensor_data)
import time
t0 = time.time()
while time.time() - t0 < 6 and len(got) < 2:
    rclpy.spin_once(n, timeout_sec=0.2)
s = got.get("scan")
if s:
    print("scan: frame=%s beams=%d angle_min=%.4f angle_max=%.4f inc_deg=%.4f time_inc=%.6f scan_time=%.5f range=[%.2f, %.2f]" % (s.header.frame_id, len(s.ranges), s.angle_min, s.angle_max, 57.29578 * s.angle_increment, s.time_increment, s.scan_time, s.range_min, s.range_max))
i = got.get("imu")
if i:
    print("imu: frame=%s orientation_cov0=%s gyro_cov0=%s accel_cov0=%s" % (i.header.frame_id, i.orientation_covariance[0], i.angular_velocity_covariance[0], i.linear_acceleration_covariance[0]))
n.destroy_node(); rclpy.shutdown()
PY

sec "topic rates (4 s each)"
for t in /mecanumbot/scan /mecanumbot/odom /mecanumbot/imu /mecanumbot/joint_states /mecanumbot/opencr_state /tf; do
  echo -n "$t: "; timeout 6 ros2 topic hz $t --window 40 2>/dev/null | grep "average rate" | tail -1 || echo "n/a"
done

sec "calibration files on the robot"
ls -la ~/calibrate 2>/dev/null | head -20
find ~ -maxdepth 4 \( -iname "*camera_info*" -o -iname "*intrinsic*" -o -iname "*calib*.yaml" \) -not -path "*/node_modules/*" 2>/dev/null | head -10

sec "joystick profile: speed limits and neck (the values the pad uses)"
JD=~/mecanumbot_ws/src/mecanumbot/mecanumbot_description/config/joystick
grep -n -E "max_lin_vel|max_ang_vel|^      (min|max|default):|neck_preset|neck_(up|down)" $JD/xbox360.yaml | head -12

sec "camera V4L2 controls (read from the device)"
python3 - <<'PY' 2>&1 | head -8
import os, sys
sys.path.insert(0, os.path.expanduser("~/d3p_capture"))
import v4l2util as v
for n in ("BRIGHTNESS", "EXPOSURE_AUTO", "EXPOSURE_ABSOLUTE", "EXPOSURE_AUTO_PRIORITY", "GAIN"):
    print(n, v.get_ctrl("/dev/video0", getattr(v, n)))
PY

sec "processes of interest"
ps -eo pid,etime,pcpu,args | grep -E "ros2|mecanumbot|slam|nav2|joy|cam" | grep -v grep | cut -c1-170

sec "camera holder"
for p in /proc/[0-9]*; do ls -l $p/fd 2>/dev/null | grep -q "/dev/video" && echo "$(basename $p): $(tr '\0' ' ' < $p/cmdline | cut -c1-150)"; done
