# c02_calibration_simple

- time (UTC): 2026-11-25T11:47:30Z
- commit: 191432289227 (uncommitted changes present)
- config hash: 6172bf1dd0fe0469
- python 3.12.4, numpy 2.5.5

## Results

- **calib_20261125_1206**: {'found': 12, 'not_found_all_corners': ['shot_05.jpg', 'shot_06.jpg'], 'n_shots': 12, 'rms_reprojection_px': 0.234, 'worst_shot_px': 0.41, 'fx': 1386.86, 'fy': 1383.31, 'cx': 633.98, 'cy': 319.7, 'dist_k1_k2_p1_p2_k3': [-0.0147, -0.01064, 0.0, 0.0, 0.0], 'hfov_deg': 49.54, 'vfov_deg': 29.17}
- **calib_20261125_1213**: {'found': 16, 'not_found_all_corners': ['shot_05.jpg', 'shot_06.jpg', 'shot_07.jpg', 'shot_08.jpg', 'shot_09.jpg', 'shot_10.jpg', 'shot_11.jpg', 'shot_12.jpg', 'shot_14.jpg', 'shot_15.jpg', 'shot_16.jpg'], 'n_shots': 16, 'rms_reprojection_px': 0.169, 'worst_shot_px': 0.268, 'fx': 1277.41, 'fy': 1273.98, 'cx': 604.1, 'cy': 344.86, 'dist_k1_k2_p1_p2_k3': [0.02082, 0.12148, 0.0, 0.0, 0.0], 'hfov_deg': 53.22, 'vfov_deg': 31.56}
- **calib_20261125_1232**: {'found': 24, 'not_found_all_corners': [], 'n_shots': 24, 'rms_reprojection_px': 0.363, 'worst_shot_px': 0.71, 'fx': 1396.14, 'fy': 1394.26, 'cx': 657.07, 'cy': 347.8, 'dist_k1_k2_p1_p2_k3': [0.15563, -2.00689, 0.0, 0.0, 0.0], 'hfov_deg': 49.25, 'vfov_deg': 28.96}
- **calib_20261125_1237**: {'found': 22, 'not_found_all_corners': ['shot_01.jpg', 'shot_02.jpg', 'shot_08.jpg', 'shot_12.jpg'], 'n_shots': 22, 'rms_reprojection_px': 0.549, 'worst_shot_px': 1.014, 'fx': 1354.53, 'fy': 1352.31, 'cx': 617.71, 'cy': 357.39, 'dist_k1_k2_p1_p2_k3': [0.09913, -0.3595, 0.0, 0.0, 0.0], 'hfov_deg': 50.58, 'vfov_deg': 29.81}
- **all_series_pooled**: {'n_shots': 74, 'rms_reprojection_px': 0.4, 'worst_shot_px': 1.046, 'fx': 1352.87, 'fy': 1349.68, 'cx': 633.02, 'cy': 354.71, 'dist_k1_k2_p1_p2_k3': [0.07374, -0.11756, 0.0, 0.0, 0.0], 'hfov_deg': 50.63, 'vfov_deg': 29.87}
- **between_series_range**: {'fx': 118.73, 'fy': 120.28, 'cx': 52.97, 'cy': 37.69, 'hfov_deg': 3.97, 'vfov_deg': 2.6}
- **bootstrap_sd_pooled**: {'fx': 18.81, 'fy': 18.81, 'cx': 5.81, 'cy': 4.41, 'hfov_deg': 0.62, 'vfov_deg': 0.4}
- **assumed_before**: {'hfov_deg': 47.7, 'vfov_deg': 27.9}
- **method**: cv2.calibrateCamera, findChessboardCornersSB, 7x10 inner corners, 15 mm squares; pinhole + 5 distortion coefficients (or k1,k2 only with --simple)
