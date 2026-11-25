# c02_camera_delta_skirt_pooled

- time (UTC): 2026-11-25T10:40:47Z
- commit: fb2610948025 (uncommitted changes present)
- config hash: 6172bf1dd0fe0469
- python 3.12.4, numpy 2.5.5

## Results

- **recording**: pooled
- **frames_used**: 62
- **step_s**: 4.0
- **camera_delta_pitch_deg**: 0.25
- **camera_delta_roll_deg**: 0.0
- **skirting_height_m**: 0.0
- **bootstrap_sd**: {'pitch': 0.66, 'roll': 0.5, 'skirting_m': 0.04}
- **bootstrap_skirting_height_counts**: {'0.00': 156, '0.04': 0, '0.06': 0, '0.08': 11, '0.10': 33}
- **score_two_edge_model**: 2.463
- **single_edge_model_best**: {'pitch': 0.25, 'roll': 0.0, 'score': 2.463}
- **score_by_skirting_height_at_best_pitch_roll**: {'0.00': 2.463, '0.04': 1.766, '0.06': 1.623, '0.08': 1.93, '0.10': 2.293}
- **method**: floor contact (height 0) and a second edge at height h (skirting top) of the LiDAR beams (0.6-5 m) vs vertical image edge energy; grid search over pitch, roll, h
