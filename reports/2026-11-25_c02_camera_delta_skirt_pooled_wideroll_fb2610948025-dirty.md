# c02_camera_delta_skirt_pooled_wideroll

- time (UTC): 2026-11-25T10:45:56Z
- commit: fb2610948025 (uncommitted changes present)
- config hash: 6172bf1dd0fe0469
- python 3.12.4, numpy 2.5.5

## Results

- **recording**: pooled_wideroll
- **frames_used**: 61
- **step_s**: 4.0
- **camera_delta_pitch_deg**: 0.25
- **camera_delta_roll_deg**: -1.0
- **skirting_height_m**: 0.0
- **bootstrap_sd**: {'pitch': 0.94, 'roll': 1.12, 'skirting_m': 0.022}
- **bootstrap_skirting_height_counts**: {'0.00': 184, '0.08': 16}
- **score_two_edge_model**: 2.389
- **single_edge_model_best**: {'pitch': 0.25, 'roll': -1.0, 'score': 2.389}
- **score_by_skirting_height_at_best_pitch_roll**: {'0.00': 2.389, '0.08': 1.747}
- **method**: floor contact (height 0) and a second edge at height h (skirting top) of the LiDAR beams (0.6-5 m) vs vertical image edge energy; grid search over pitch, roll, h
