"""Relocalization of the images of a folder in an optimized map (AirSLAM_mapv1.bin)."""
import sys
from pathlib import Path

from launch import LaunchDescription

sys.path.insert(0, str(Path(__file__).resolve().parent))
from airslam_launch import SOURCE, arguments, program  # noqa: E402


def generate_launch_description():
    strings = {
        "camera_config_path": ("", "camera config (empty: the one of the dataset)"),
        "map_root": ("", "folder of the optimized map"),
        "voc_path": (str(SOURCE / "voc" / "point_voc_L4.bin"), "vocabulary"),
        "dataroot": ("", "folder with the query images"),
        "traj_path": ("", "output file (empty: relocalization.txt in map_root)"),
    }
    return LaunchDescription(
        arguments(strings, "relocalization.rviz") + program("relocalization_node", "reloc", strings))
