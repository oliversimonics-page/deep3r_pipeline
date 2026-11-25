# c02_camera_delta_skirt_pooled_fov502

- time (UTC): 2026-11-25T11:49:36Z
- commit: 480901073345
- config hash: df12a79856901f59
- python 3.12.4, numpy 2.5.5

## Results

- **recording**: pooled_fov502
- **frames_used**: 63
- **step_s**: 4.0
- **camera_delta_pitch_deg**: 0.5
- **camera_delta_roll_deg**: -1.0
- **skirting_height_m**: 0.0
- **bootstrap_sd**: {'pitch': 0.36, 'roll': 0.91, 'skirting_m': 0.0}
- **bootstrap_skirting_height_counts**: {'0.00': 200, '0.08': 0}
- **score_two_edge_model**: 2.798
- **single_edge_model_best**: {'pitch': 0.5, 'roll': -1.0, 'score': 2.798}
- **score_by_skirting_height_at_best_pitch_roll**: {'0.00': 2.798, '0.08': 1.933}
- **method**: floor contact (height 0) and a second edge at height h (skirting top) of the LiDAR beams (0.6-5 m) vs vertical image edge energy; grid search over pitch, roll, h
