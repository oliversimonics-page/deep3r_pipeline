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

## 2026-11-25 — standard capture setup: neck 5.00 (approached from below), rotation cap 20 deg/s
User asked for a fixed camera pose and capture rules and authorised neck, camera and rotation-speed settings. Test clips at neck 4.76 / 4.90 / 5.00 / 5.10 (20 s each, `data/recordings/neck_test_20261125`).
**Chosen: neck command 5.00** (500 ticks, TF pitch −1.45°): the scan stripe sits mid-image (~55% down) for walls at 2–3 m, visible down to ~0.35 m, floor visible beyond ~0.8 m; 4.76 (the 2026-11-18 session) shows the stripe at ~30% and half the image is carpet, 5.10 shows almost no floor. Deciding image: frame #150 of the 5.00 clip, `reports/c02_overlays/neck_test_n500.jpg` (plain frame: `neck_500_decision_frame150.jpg`).
**Backlash:** approaching 5.00 from below reproduces the image to 0.00–0.07 px (3 runs); approaching from above (7.0 or 8.6) leaves the view 0.61–0.66° (15–17 px) different. So the neck is always commanded 3.00 first, then 5.00 (`capture/d3p_record_start.sh`).
**Joystick profiles** (robot, originals in `~/d3p_capture/backup_20261125`): `max_ang_vel` 1.092 → 0.35 rad/s (≈20°/s; earlier blur analysis: floor fits collapse above ~30°/s); neck range 4.9–5.0, default 5.0, neck_up/neck_down bindings removed, neck_preset 5.0; reloaded live via `reload_profile`.
Camera: MJPG 1280×720 @30 (29.9–30.0 measured), manual exposure 15 ms, auto-priority off, gain 0, brightness 128.
Fitted camera delta at 5.00 (19 static frames, provisional): pitch −0.75°, roll −1.5°; the values at 4.76/4.90 differ by about 1° (4.76: −0.5° now vs −2.0° on 2026-11-18), so the delta must still be estimated per recording. Settings are in `capture/capture_profile.yaml`, the robot snapshot in `capture/session_info_20261125.txt`. *Decided by:* user (authorisation and goals), Claude (values). *Affects:* P2/P4 capture protocol, C2.

## 2026-11-25 — from now on only the three recordings of 2026-11-25
User: work only with the three recordings of 2026-11-25 (robot driven by the user; `d3p_20261125_1118`, `_1122`, `_1124`; 30.0 fps MJPG, neck 5.00 = TF pitch −1.45° for 100% of frames, 86–92 s, 2712/2535/2599 frames after trimming 1 s each end, 0 dropped, stripe visible in 100% of sampled frames with a median of 22–23 points) and forget everything else; the plan page `p9-project-plan.html` is rewritten accordingly.
Consequences: (1) the 2026-11-18 relaxation to 7 fps is void, `contract.min_image_fps` = 25.0. (2) The old recordings (five 2026-11-04 recordings, room_1512, the 2026-11-18 30 fps recording) and their reference numbers (69 / 55 / 41 %) are no longer test data or gate references; the v1 gate no longer "reproduces the old numbers": the v1 chain is run on the three recordings and its metrics become the reference (golden numbers) for the regression tests. (3) Their integration tests and dataset manifests were removed (still in git history); old reports and scripts remain as history. (4) New manifest `datasets/robot_20261125.yaml` and camera-delta file `datasets/robot_20261125_camera.yaml`.
Content of the recordings (odometry): 1118: 92 s, 7.3 m path, 22 s standing, 6 s turning in place; 1122: 86 s, 13.8 m, net yaw −351°; 1124: 89 s, 13.5 m. None returns to its start (2.4–4.0 m away), so there is no loop closure; whether any contains a flat-wall view or tape-measured objects is not known yet. Pooled camera delta at neck 5.00: pitch −2.0° (sd 0.27), roll 0.0° (sd 0.83); per recording pitch −0.75 / −2.0 / −2.0.
*Decided by:* user. *Affects:* C0–C11 gates, P2, P4, plan page.

## 2026-11-25 — correction: camera delta at neck 5.00 is pitch +0.25°, roll −1.0° (the −2.0° was the skirting top)
User review of the neck test overlays: the green floor-contact dots sat on the top of the dark skirting board along the walls, not on its bottom edge where it meets the carpet; only the neck-4.90 clip (+0.25° / −3.0°) looked right. Cause: the single-edge estimator maximises vertical edge energy at the projected floor contact and the stronger skirting-top edge wins (a ~2.25° pitch ambiguity, about 8 cm skirting at 2–3 m). The estimator was rerun on the three recordings (`scripts/c02_estimate_delta_skirt.py`, 61 frames): **pitch +0.25°, roll −1.0°**, bootstrap sd 0.94° / 1.12° (the objective has two peaks; the second-edge-at-8-cm model scored lower, 1.75 vs 2.39). This supersedes −2.0° / 0.0° (pooled) and the −0.75° / −1.5° clip value. Overlays at +0.25 / −1.0 (`reports/c02_overlays/delta_check_{1118,1122,1124}.jpg`): floor dots on the skirting bottom / carpet edge, scan-plane dots just above the skirting; awaiting the user's sign-off. *Decided by:* Claude, user to sign off. *Affects:* C2, C3, C8–C11.
