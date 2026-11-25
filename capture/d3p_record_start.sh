#!/bin/bash
# Starts a standardised d3p recording on the robot. Run on the robot:  bash ~/d3p_capture/d3p_record_start.sh
# Sets the neck (always approached from below: from above the servo stops 0.65 deg higher), starts the 30 fps MJPG camera node
# (manual exposure 15 ms), snapshots the robot settings, and starts the rosbag. Stop with:  bash ~/d3p_capture/d3p_record_stop.sh
source /opt/ros/humble/setup.bash
source ~/mecanumbot_ws/install/setup.bash 2>/dev/null
export ROS_DOMAIN_ID=19 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
NECK=5.00
NAME=d3p_$(date +%Y%m%d_%H%M)
DIR=~/bags/$NAME
mkdir -p "$DIR"
echo "$NAME" > ~/bags/LAST_D3P

if pgrep -f "[r]os2 bag record" >/dev/null; then echo "A recording is already running; stop it first (d3p_record_stop.sh)."; exit 1; fi

pub() { ros2 topic pub -r 5 --times 10 /cmd_accessory_pos mecanumbot_msgs/msg/AccessMotorCmd "{n_pos: $1, gl_pos: 5.12, gr_pos: 5.12}" >/dev/null 2>&1; }
echo "[1/3] neck: down to 3.00, then up to $NECK (approach from below)"
pub 3.0; sleep 4
pub $NECK; sleep 4

echo "[2/3] camera node (MJPG 1280x720 @30, exposure 15 ms)"
if ! pgrep -f "[c]amera_capture_node.py" >/dev/null; then
  (cd ~/d3p_capture && nohup python3 camera_capture_node.py --ros-args -p exposure_100us:=150 > "$DIR/camera_node.log" 2>&1 &)
  sleep 5
fi
HZ=$(timeout 6 ros2 topic hz /mecanumbot/camera/image/compressed 2>&1 | grep -m1 "average rate" | awk '{print $3}')
echo "    image rate: ${HZ:-unknown} Hz"
if [ -z "$HZ" ] || [ "${HZ%.*}" -lt 25 ]; then echo "ERROR: the camera does not give ~30 fps (got '${HZ}'); not recording."; exit 2; fi

echo "[3/3] recording -> $DIR/bag"
nohup ros2 bag record -o "$DIR/bag" /tf_static /tf /mecanumbot/scan /mecanumbot/opencr_state /mecanumbot/odom /mecanumbot/joint_states \
  /mecanumbot/imu /mecanumbot/camera/image/compressed /mecanumbot/joy /map /cmd_vel /cmd_accessory_pos > "$DIR/record.log" 2>&1 &
sleep 3
if pgrep -f "[r]os2 bag record" >/dev/null; then echo "RECORDING STARTED: $NAME  (you can drive now; turn slowly, rotation is capped at 20 deg/s; the settings snapshot finishes in the background in ~80 s)"; else echo "ERROR: the bag recorder did not start, see $DIR/record.log"; exit 3; fi
cp ~/d3p_capture/capture_profile.yaml "$DIR/" 2>/dev/null
(timeout 150 bash ~/d3p_capture/session_info.sh > "$DIR/session_info_start.txt" 2>&1 &)
