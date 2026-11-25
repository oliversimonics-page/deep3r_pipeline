#!/bin/bash
# Stops the recording started by d3p_record_start.sh and the camera node. Run on the robot:  bash ~/d3p_capture/d3p_record_stop.sh
source /opt/ros/humble/setup.bash
source ~/mecanumbot_ws/install/setup.bash 2>/dev/null
export ROS_DOMAIN_ID=19 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
NAME=$(cat ~/bags/LAST_D3P 2>/dev/null)
DIR=~/bags/$NAME

pkill -INT -f "[r]os2 bag record"
for i in $(seq 1 30); do pgrep -f "[r]os2 bag record" >/dev/null || break; sleep 1; done
if pgrep -f "[r]os2 bag record" >/dev/null; then echo "recorder did not exit in 30 s"; else echo "recorder stopped cleanly"; fi
pkill -f "[c]amera_capture_node.py"

echo "recording: $DIR"
du -sh "$DIR/bag" 2>/dev/null
ls "$DIR/bag" 2>/dev/null
grep -E "Duration|Message count" "$DIR/bag/metadata.yaml" 2>/dev/null | head -3
