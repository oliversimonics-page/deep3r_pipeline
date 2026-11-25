# c02_camera_delta_neck_test_n476

- time (UTC): 2026-11-25T09:48:38Z
- commit: acd9df4d437f
- config hash: 8d3c05dccd862c70
- python 3.12.4, numpy 2.5.5

## Results

- **recording**: neck_test_n476
- **frames_used**: 19
- **step_s**: 1.0
- **camera_delta_pitch_deg**: -0.5
- **camera_delta_roll_deg**: -2.0
- **bootstrap_sd_pitch_deg**: 0.0
- **bootstrap_sd_roll_deg**: 0.22
- **bootstrap_95pct_pitch_deg**: [-0.5, -0.5]
- **bootstrap_95pct_roll_deg**: [-2.5, -2.0]
- **score_at_best**: 4.987
- **score_at_best_roll_row_mean_over_pitch**: 1.106
- **score_at_configured_legacy_delta**: 1.42
- **pitch_profile_at_best_roll**: {'-8.00': 0.536, '-7.00': 2.25, '-6.00': 0.736, '-5.00': 0.616, '-4.00': 2.221, '-3.00': 0.107, '-2.00': 0.278, '-1.00': 0.214, '+0.00': 0.84, '+1.00': 0.972, '+2.00': 0.936, '+3.00': 1.14, '+4.00': 0.982, '+5.00': 1.481, '+6.00': 1.146, '+7.00': 0.974, '+8.00': 1.087}
- **method**: floor-contact points of the LiDAR beams (0.6-5 m) vs vertical image edge energy; grid search; bootstrap over frames
