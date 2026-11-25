#!/bin/bash
# Offline slam_toolbox on a recorded bag, isolated from the robot's live ROS graph (own DDS domain 77, localhost only) and at the lowest CPU priority.
# It replays /scan, /tf, /tf_static of the bag at real time, resamples every scan to exactly 200 beams (Karto drops scans with a different beam count),
# and records the resulting /tf (bag tf + slam map->odom) into <out_dir>.
# usage: bash ~/d3p_slam/d3p_slam_run.sh <bag_dir> <out_dir>
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=77 ROS_LOCALHOST_ONLY=1
BAG=$1; OUT=$2
LOGD="$(dirname "$OUT")/log_$(basename "$OUT")"
rm -rf "$OUT" "$LOGD"; mkdir -p "$LOGD"
sed 's#scan_topic: /mecanumbot/scan#scan_topic: /mecanumbot/scan_200#' ~/d3p_slam/params.yaml > ~/d3p_slam/params_200.yaml
nice -n 19 /opt/ros/humble/lib/slam_toolbox/sync_slam_toolbox_node --ros-args --params-file ~/d3p_slam/params_200.yaml -p use_sim_time:=true > "$LOGD/slam.log" 2>&1 &
SP=$!
nice -n 19 python3 ~/d3p_slam/d3p_scan_resample.py > "$LOGD/resample.log" 2>&1 &
XP=$!
sleep 5
nice -n 19 ros2 bag record -o "$OUT" /tf --use-sim-time > "$LOGD/rec.log" 2>&1 &
RP=$!
sleep 4
nice -n 19 ros2 bag play "$BAG" --clock 100 --topics /mecanumbot/scan /tf /tf_static --rate 1.0 > "$LOGD/play.log" 2>&1
sleep 6
kill -INT $RP; sleep 4
kill -INT $SP; kill $XP; sleep 3
kill -9 $SP $XP 2>/dev/null
echo "SLAM_DONE $(basename "$BAG") $(du -sh "$OUT" | cut -f1) rejected=$(grep -c contains "$LOGD/slam.log")"
