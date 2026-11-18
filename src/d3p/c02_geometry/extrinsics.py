"""C2 extrinsics: the camera pose in the robot base, with the measured constant offset to the neck model.

Convention (identical to the server's `extrinsic_autocal.camera_delta`): the true camera rotation is R_bo @ D, D = yaw_cam @ rot_x(pitch) @ rot_z(roll);
in the optical frame rot_x(+a) tips the view up and rot_z(+b) drops the right side. Measured offset (2026-11-04): pitch +6.57 deg, roll -3.06 deg."""

import numpy as np

E_Z = np.array([0.0, 0.0, 1.0])


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)


def camera_delta(r_bo, pitch, roll, yaw=0.0):
    """Rotation D in the optical frame so that the true extrinsic is R_bo @ D. Angles in radians; yaw is about the base's vertical (positive left)."""
    yaw_cam = r_bo.T @ rot_z(yaw) @ r_bo
    return yaw_cam @ rot_x(pitch) @ rot_z(roll)


def camera_pitch_roll(r_bo):
    """Pitch (positive up) and roll (positive right side down) of an extrinsic rotation, radians."""
    fwd = r_bo @ E_Z
    right = r_bo @ np.array([1.0, 0.0, 0.0])
    return float(np.arcsin(np.clip(fwd[2], -1, 1))), float(-np.arcsin(np.clip(right[2], -1, 1)))


def corrected_T_base_optical(T_bo, pitch_deg, roll_deg, yaw_deg=0.0):
    """T_base_optical from the TF tree with the measured pitch/roll offset applied."""
    out = np.array(T_bo, float)
    out[:3, :3] = T_bo[:3, :3] @ camera_delta(T_bo[:3, :3], np.deg2rad(pitch_deg), np.deg2rad(roll_deg), np.deg2rad(yaw_deg))
    return out
