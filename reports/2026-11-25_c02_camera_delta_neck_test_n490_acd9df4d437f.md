# c02_camera_delta_neck_test_n490

- time (UTC): 2026-11-25T09:49:04Z
- commit: acd9df4d437f
- config hash: 8d3c05dccd862c70
- python 3.12.4, numpy 2.5.5

## Results

- **recording**: neck_test_n490
- **frames_used**: 19
- **step_s**: 1.0
- **camera_delta_pitch_deg**: 0.25
- **camera_delta_roll_deg**: -3.0
- **bootstrap_sd_pitch_deg**: 0.0
- **bootstrap_sd_roll_deg**: 0.0
- **bootstrap_95pct_pitch_deg**: [0.25, 0.25]
- **bootstrap_95pct_roll_deg**: [-3.0, -3.0]
- **score_at_best**: 5.421
- **score_at_best_roll_row_mean_over_pitch**: 1.006
- **score_at_configured_legacy_delta**: 1.297
- **pitch_profile_at_best_roll**: {'-8.00': 0.992, '-7.00': 1.541, '-6.00': 0.199, '-5.00': 0.887, '-4.00': 1.258, '-3.00': 0.15, '-2.00': 0.289, '-1.00': 0.443, '+0.00': 0.81, '+1.00': 0.919, '+2.00': 1.021, '+3.00': 0.785, '+4.00': 0.809, '+5.00': 0.93, '+6.00': 1.035, '+7.00': 1.255, '+8.00': 1.074}
- **method**: floor-contact points of the LiDAR beams (0.6-5 m) vs vertical image edge energy; grid search; bootstrap over frames
