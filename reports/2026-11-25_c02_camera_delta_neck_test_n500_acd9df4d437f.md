# c02_camera_delta_neck_test_n500

- time (UTC): 2026-11-25T09:49:26Z
- commit: acd9df4d437f
- config hash: 8d3c05dccd862c70
- python 3.12.4, numpy 2.5.5

## Results

- **recording**: neck_test_n500
- **frames_used**: 19
- **step_s**: 1.0
- **camera_delta_pitch_deg**: -0.75
- **camera_delta_roll_deg**: -1.5
- **bootstrap_sd_pitch_deg**: 0.0
- **bootstrap_sd_roll_deg**: 0.0
- **bootstrap_95pct_pitch_deg**: [-0.75, -0.75]
- **bootstrap_95pct_roll_deg**: [-1.5, -1.5]
- **score_at_best**: 6.056
- **score_at_best_roll_row_mean_over_pitch**: 0.586
- **score_at_configured_legacy_delta**: 0.779
- **pitch_profile_at_best_roll**: {'-8.00': 0.145, '-7.00': 0.247, '-6.00': 0.12, '-5.00': 0.084, '-4.00': 0.168, '-3.00': 0.193, '-2.00': 0.098, '-1.00': 0.917, '+0.00': 0.164, '+1.00': 1.344, '+2.00': 0.326, '+3.00': 0.383, '+4.00': 0.232, '+5.00': 0.539, '+6.00': 1.399, '+7.00': 0.732, '+8.00': 0.968}
- **method**: floor-contact points of the LiDAR beams (0.6-5 m) vs vertical image edge energy; grid search; bootstrap over frames
