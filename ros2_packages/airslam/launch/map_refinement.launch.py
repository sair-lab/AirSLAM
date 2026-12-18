"""Loop closing and global optimization of a map: reads AirSLAM_mapv0.bin, saves AirSLAM_mapv1.bin and trajectory_v1.txt."""
import sys
from pathlib import Path

from launch import LaunchDescription

sys.path.insert(0, str(Path(__file__).resolve().parent))
from airslam_launch import SOURCE, arguments, program  # noqa: E402


def generate_launch_description():
    strings = {
        "map_root": ("", "saving_dir of the mapping"),
        "voc_path": (str(SOURCE / "voc" / "point_voc_L4.bin"), "vocabulary"),
    }
    others = {"breakpoint": ("0", "1: wait for the key c after every step")}
    return LaunchDescription(
        arguments({**strings, **others}, "map_optimization.rviz")
        + program("map_refinement_node", "mr", strings, {"breakpoint": int}))
