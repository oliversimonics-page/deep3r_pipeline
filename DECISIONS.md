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

## 2026-11-21 — camera_delta is per recording, not a constant
Pitch sweep on the 30 fps recording (`reports/c02_overlays/pitch_sweep.jpg`, TF pitch −8.41°, 4 frames): with delta pitch 0° the projected LiDAR stripe sits just above the wall/floor boundary (expected for a scan plane 0.132 m above the floor); with +3° and the configured +6.57° it falls on the carpet (≈160 px too low at +6.57°). The +6.57°/−3.06° were measured on 2026-11-04 at other neck positions and do not transfer. Visual estimate only (±1°).
Consequence: C2 must estimate the delta per recording (floor/wall-base fit); `geometry.camera_delta_*` in `pipeline.yaml` stays as the legacy default and must not be used for new recordings without checking. The edge-correlation measure was inconclusive on all recordings (beam spacing ≈46 px) and is no longer a gate criterion; the gate is visual review plus the per-recording delta estimate. K/distortion still need P3 calibration. *Decided by:* Claude (evidence-based), pending user sign-off on the overlay sheet. *Affects:* C2, C3, C8–C11.

## 2026-11-21 — camera delta of the 30 fps recording: pitch −2.0°, roll −1.5°
Only the 30 fps recording `d3p_30fps_20261118_1559` is used (user instruction). Floor-contact edge fit (110 frames, grid search): **pitch −2.0°, roll −1.5°** (TF pitch −8.41°). Score 4.97 at the optimum vs ≈0.8–2.1 elsewhere (0.9 mean); the legacy +6.57°/−3.06° scores 1.37. Visual check `reports/c02_overlays/delta_check_30fps.jpg`: floor-contact points sit on wall base / skirting / object feet. This replaces the "≈0°" visual estimate of the earlier entry (that was too coarse). Saved in `datasets/d3p_30fps_20261118_1559_camera.yaml`; `pipeline.yaml` geometry delta is left as the legacy default. *Decided by:* Claude (evidence), user to sign off the overlay. *Affects:* C2, C3, C8–C11.

## 2026-11-21 — user review of the 30 fps camera delta; next recordings should look higher
User: the real floor is slightly lower in the image than the projected floor-contact points (small residual of the −2.0°/−1.5° fit; not corrected, within the stated uncertainty ±0.25°/±0.5° plus the uncalibrated K). User instruction: for future recordings the camera should look higher than in `d3p_30fps_20261118_1559` (TF pitch −8.41°). *Decided by:* user. *Affects:* P2 capture setup (neck position), C2.
