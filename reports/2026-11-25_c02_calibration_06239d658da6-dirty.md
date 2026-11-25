# c02_calibration

- time (UTC): 2026-11-25T11:26:39Z
- commit: 06239d658da6 (uncommitted changes present)
- config hash: 6172bf1dd0fe0469
- python 3.12.4, numpy 2.5.5

## Results

- **calib_20261125_1206**: {'found': 12, 'not_found_all_corners': ['shot_05.jpg', 'shot_06.jpg'], 'n_shots': 12, 'rms_reprojection_px': 0.227, 'worst_shot_px': 0.429, 'fx': 1385.93, 'fy': 1382.21, 'cx': 606.89, 'cy': 320.59, 'dist_k1_k2_p1_p2_k3': [0.07338, -2.08742, -0.00221, -0.00689, 17.05864], 'hfov_deg': 49.57, 'vfov_deg': 29.2}
- **calib_20261125_1213**: {'found': 16, 'not_found_all_corners': ['shot_05.jpg', 'shot_06.jpg', 'shot_07.jpg', 'shot_08.jpg', 'shot_09.jpg', 'shot_10.jpg', 'shot_11.jpg', 'shot_12.jpg', 'shot_14.jpg', 'shot_15.jpg', 'shot_16.jpg'], 'n_shots': 16, 'rms_reprojection_px': 0.152, 'worst_shot_px': 0.248, 'fx': 1276.12, 'fy': 1270.89, 'cx': 572.73, 'cy': 350.57, 'dist_k1_k2_p1_p2_k3': [-0.04355, 0.95497, 0.00018, -0.00741, -2.99758], 'hfov_deg': 53.27, 'vfov_deg': 31.63}
- **all_series_pooled**: {'n_shots': 28, 'rms_reprojection_px': 0.194, 'worst_shot_px': 0.422, 'fx': 1377.31, 'fy': 1373.84, 'cx': 611.62, 'cy': 344.22, 'dist_k1_k2_p1_p2_k3': [-0.02596, 0.9443, -0.00095, -0.00617, -3.03051], 'hfov_deg': 49.85, 'vfov_deg': 29.37}
- **between_series_difference**: {'fx': 109.81, 'fy': 111.32, 'cx': 34.16, 'cy': 29.98, 'hfov_deg': 3.7, 'vfov_deg': 2.43}
- **bootstrap_sd_pooled**: {'fx': 25.8, 'fy': 25.9, 'cx': 14.91, 'cy': 9.85, 'hfov_deg': 0.85, 'vfov_deg': 0.55}
- **assumed_before**: {'hfov_deg': 47.7, 'vfov_deg': 27.9}
- **method**: cv2.calibrateCamera, findChessboardCornersSB, 7x10 inner corners, 15 mm squares; pinhole + 5 distortion coefficients
