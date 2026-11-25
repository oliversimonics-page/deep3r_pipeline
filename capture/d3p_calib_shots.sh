#!/bin/bash
# Interactive checkerboard shots for the camera calibration. Run on the robot with a terminal (ssh -t):  bash ~/d3p_capture/d3p_calib_shots.sh
# Sets the standard neck pose (5.00, from below), starts the camera node (MJPG 1280x720 @30, exposure 15 ms), then saves one JPEG per Enter press.
source /opt/ros/humble/setup.bash
source ~/mecanumbot_ws/install/setup.bash 2>/dev/null
export ROS_DOMAIN_ID=19 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
DIR=~/calib/calib_$(date +%Y%m%d_%H%M)
mkdir -p "$DIR"
echo "$DIR" > ~/calib/LAST_CALIB

pub() { ros2 topic pub -r 5 --times 10 /cmd_accessory_pos mecanumbot_msgs/msg/AccessMotorCmd "{n_pos: $1, gl_pos: 5.12, gr_pos: 5.12}" >/dev/null 2>&1; }
echo "neck: 3.00 -> 5.00 (approach from below)"; pub 3.0; sleep 4; pub 5.00; sleep 4

STARTED=0
if ! pgrep -f "[c]amera_capture_node.py" >/dev/null; then
  (cd ~/d3p_capture && nohup python3 camera_capture_node.py --ros-args -p exposure_100us:=150 > "$DIR/camera_node.log" 2>&1 &)
  STARTED=1; sleep 5
fi
cp ~/d3p_capture/capture_profile.yaml "$DIR/" 2>/dev/null

N=0
echo
echo "Hold the board still, keep ALL its corners inside the image, then press Enter. Type q + Enter to finish. Target: 25 sharp shots."
while true; do
  read -r -p "[$N shots] Enter = shot, q = quit > " ans
  [ "$ans" = "q" ] && break
  sleep 0.6
  N=$((N+1))
  python3 ~/d3p_capture/d3p_calib_shot.py "$DIR" "$N" || N=$((N-1))
done

[ "$STARTED" = 1 ] && pkill -f "[c]amera_capture_node.py"
echo "done: $N shots in $DIR"
