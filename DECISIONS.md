# Decision log

Format: date, decision, reason, who decided, what it affects. Newest last.

## 2026-11-18 — working copy lives on nipg1
The pipeline runs on nipg1 (GPU jobs via SLURM, the recordings and the weights are there). The Windows copy is only used for authoring; `sync_to_nipg1.sh` pushes it. *Decided by:* user. *Affects:* all components.

## 2026-11-18 — the image-rate requirement is relaxed to 7 fps
The plan asked new recordings to run at about 30 fps (MJPG). The user decided that the existing ≈7.5 fps recordings are good enough for now; 30 fps is desirable but not required.
`contract.min_image_fps` is therefore 7.0 (it rejects anything slower than the legacy recordings, 7.06–7.49 fps measured).
A 30 fps recording exists on the robot (`d3p_30fps_20261118_1559`, 230.9 s, 6926 images = 30.0 fps) and can be added later; it is not needed to close C1.
*Decided by:* user. *Affects:* C1 gate, P2 gate; C4/C5 should still make the keyframe selection independent of the frame rate.

## 2026-11-18 — recordings used as test data
Five 2026-11-04 recordings (frames extracted by the old script, `~/deep3r_replay/frames`) and `room_1512` (rosbag2 with the SLAM `map->odom` from a second bag, `~/deep3r_replay/room_1512`). *Decided by:* user (six recordings are enough).
