# c02_calibration_simple

- time (UTC): 2026-11-25T11:28:13Z
- commit: 06239d658da6 (uncommitted changes present)
- config hash: 6172bf1dd0fe0469
- python 3.12.4, numpy 2.5.5

## Results

- **calib_20261125_1206**: {'found': 12, 'not_found_all_corners': ['shot_05.jpg', 'shot_06.jpg'], 'n_shots': 12, 'rms_reprojection_px': 0.234, 'worst_shot_px': 0.41, 'fx': 1386.86, 'fy': 1383.31, 'cx': 633.98, 'cy': 319.7, 'dist_k1_k2_p1_p2_k3': [-0.0147, -0.01064, 0.0, 0.0, 0.0], 'hfov_deg': 49.54, 'vfov_deg': 29.17}
- **calib_20261125_1213**: {'found': 16, 'not_found_all_corners': ['shot_05.jpg', 'shot_06.jpg', 'shot_07.jpg', 'shot_08.jpg', 'shot_09.jpg', 'shot_10.jpg', 'shot_11.jpg', 'shot_12.jpg', 'shot_14.jpg', 'shot_15.jpg', 'shot_16.jpg'], 'n_shots': 16, 'rms_reprojection_px': 0.169, 'worst_shot_px': 0.268, 'fx': 1277.41, 'fy': 1273.98, 'cx': 604.1, 'cy': 344.86, 'dist_k1_k2_p1_p2_k3': [0.02082, 0.12148, 0.0, 0.0, 0.0], 'hfov_deg': 53.22, 'vfov_deg': 31.56}
- **all_series_pooled**: {'n_shots': 28, 'rms_reprojection_px': 0.204, 'worst_shot_px': 0.417, 'fx': 1370.45, 'fy': 1367.61, 'cx': 635.29, 'cy': 344.18, 'dist_k1_k2_p1_p2_k3': [0.02775, 0.12585, 0.0, 0.0, 0.0], 'hfov_deg': 50.07, 'vfov_deg': 29.5}
- **between_series_difference**: {'fx': 109.45, 'fy': 109.33, 'cx': 29.88, 'cy': 25.16, 'hfov_deg': 3.68, 'vfov_deg': 2.39}
- **bootstrap_sd_pooled**: {'fx': 21.1, 'fy': 21.01, 'cx': 6.02, 'cy': 3.36, 'hfov_deg': 0.69, 'vfov_deg': 0.44}
- **assumed_before**: {'hfov_deg': 47.7, 'vfov_deg': 27.9}
- **method**: cv2.calibrateCamera, findChessboardCornersSB, 7x10 inner corners, 15 mm squares; pinhole + 5 distortion coefficients (or k1,k2 only with --simple)
