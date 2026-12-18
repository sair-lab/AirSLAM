"""Mapping (VO/VIO) with a dataset folder (dataroot:=...) or, without dataroot, with image and IMU topics."""
import sys
from pathlib import Path

from launch import LaunchDescription

sys.path.insert(0, str(Path(__file__).resolve().parent))
from airslam_launch import arguments, program  # noqa: E402


def generate_launch_description():
    strings = {
        "camera_config_path": ("", "camera config (empty: the one of the dataset)"),
        "dataroot": ("", "dataset folder with cam0/, cam1/ and imu0/ (empty: use the topics)"),
        "saving_dir": ("", "output folder of the trajectory and the map (empty: they are not saved)"),
        "left_image_topic": ("", "empty: left_image_topic of the camera config"),
        "right_image_topic": ("", "empty: right_image_topic of the camera config"),
        "imu_topic": ("", "empty: imu_topic of the camera config"),
    }
    others = {
        "sync_tolerance": ("0.005", "largest time difference of a left and a right image in seconds"),
        "image_queue_size": ("20", "waiting images, older ones are dropped if the system is too slow"),
    }
    return LaunchDescription(
        arguments({**strings, **others}, "vo.rviz")
        + program("visual_odometry_node", "vo", strings, {"sync_tolerance": float, "image_queue_size": int}))
