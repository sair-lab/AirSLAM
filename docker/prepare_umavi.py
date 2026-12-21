#!/usr/bin/env python3
"""Prepare a UMA-VI sequence for AirVO and its evaluation.

* <out>/airvo_input/cam0, cam1: links to the Bumblebee2 stereo images (ASL layout,
  file names are nanosecond timestamps, which AirVO's Dataset reads).
* <out>/gt_tum.txt: the sequence's pseudo ground truth (imu0_trajectory.csv,
  start and end segments only) expressed in the left-camera (cam0) frame and on
  the camera clock, TUM format, so it is comparable with AirVO's camera poses.
* <out>/gt_imu_tum.txt: the same ground truth unchanged (IMU frame, IMU clock).

Extrinsics and time shift: UMA-VI calibration_files/camchain-imu-bumblebee.yaml.
"""
import os
import sys

import numpy as np

# cam0 <- imu0 (T_cam_imu) and t_imu = t_cam + shift, from camchain-imu-bumblebee.yaml.
T_CAM_IMU = np.array([
    [-0.9999193557683889, 0.0078087424182379074, 0.010015263430135759, 0.04560803849154623],
    [-0.007982464004835765, -0.9998163145030406, -0.017424624012229308, 0.11460657726930963],
    [0.009877359370849279, -0.017503165296644745, 0.9997980180898823, 0.00939792035366669],
    [0.0, 0.0, 0.0, 1.0],
])
TIMESHIFT_CAM_IMU = 0.009104475174114907


def quat_to_rot(qw, qx, qy, qz):
    q = np.array([qw, qx, qy, qz], dtype=float)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def rot_to_quat(r):
    """Return (qx, qy, qz, qw) of a rotation matrix."""
    tr = np.trace(r)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        qw, qx = 0.25 * s, (r[2, 1] - r[1, 2]) / s
        qy, qz = (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
        qw, qx = (r[2, 1] - r[1, 2]) / s, 0.25 * s
        qy, qz = (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
        qw, qx = (r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s
        qy, qz = 0.25 * s, (r[1, 2] + r[2, 1]) / s
    else:
        s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
        qw, qx = (r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s
        qy, qz = (r[1, 2] + r[2, 1]) / s, 0.25 * s
    return qx, qy, qz, qw


def main():
    if len(sys.argv) != 3:
        print("usage: prepare_umavi.py <sequence_dir> <out_dir>", file=sys.stderr)
        return 2
    seq_dir, out_dir = sys.argv[1], sys.argv[2]
    in_dir = os.path.join(out_dir, "airvo_input")
    os.makedirs(in_dir, exist_ok=True)
    for cam in ("cam0", "cam1"):
        link = os.path.join(in_dir, cam)
        if not os.path.lexists(link):
            os.symlink(os.path.abspath(os.path.join(seq_dir, cam)), link)

    gt = np.loadtxt(os.path.join(seq_dir, "imu0_trajectory.csv"), delimiter=",", comments="#")
    t_imu_cam = np.linalg.inv(T_CAM_IMU)
    with open(os.path.join(out_dir, "gt_tum.txt"), "w", encoding="utf-8") as f_cam, \
            open(os.path.join(out_dir, "gt_imu_tum.txt"), "w", encoding="utf-8") as f_imu:
        for row in gt:
            t_ns, tx, ty, tz, qw, qx, qy, qz = row
            t_imu = t_ns * 1e-9
            f_imu.write(f"{t_imu:.9f} {tx:.9f} {ty:.9f} {tz:.9f} {qx:.9f} {qy:.9f} {qz:.9f} {qw:.9f}\n")
            t_w_i = np.eye(4)
            t_w_i[:3, :3] = quat_to_rot(qw, qx, qy, qz)
            t_w_i[:3, 3] = [tx, ty, tz]
            t_w_c = t_w_i @ t_imu_cam
            cx, cy, cz, cw = rot_to_quat(t_w_c[:3, :3])
            p = t_w_c[:3, 3]
            f_cam.write(f"{t_imu - TIMESHIFT_CAM_IMU:.9f} {p[0]:.9f} {p[1]:.9f} {p[2]:.9f} "
                        f"{cx:.9f} {cy:.9f} {cz:.9f} {cw:.9f}\n")
    n_img = len(os.listdir(os.path.join(seq_dir, "cam0", "data")))
    print(f"[demo] prepared {n_img} stereo pairs, {len(gt)} ground-truth poses")
    return 0


if __name__ == "__main__":
    sys.exit(main())
