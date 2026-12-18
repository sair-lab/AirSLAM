"""Shared parts of the AirSLAM launch files."""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

SHARE = Path(get_package_share_directory("air_slam_ros2"))
SOURCE = Path((SHARE / "source_dir").read_text().strip())  # the repository: configs/, output/ (models) and voc/

# config files of every dataset: configs/visual_odometry/vo_<>, configs/map_refinement/mr_<>,
# configs/relocalization/reloc_<> and configs/camera/<>
DATASETS = {
    "euroc": dict(vo="euroc", mr="euroc", reloc="euroc", camera="euroc"),
    "euroc_dark": dict(vo="euroc_dark", mr="euroc", reloc="euroc", camera="dark_euroc"),
    "oivio": dict(vo="oivio", mr="oivio", camera="oivio"),
    "uma_bumblebee": dict(vo="uma_bumblebee", camera="uma_bumblebee"),
    "tartanair": dict(vo="tartanair", mr="tartanair", reloc="tartanair", camera="tartanair"),
}
FOLDERS = {"vo": "visual_odometry", "mr": "map_refinement", "reloc": "relocalization"}


def arguments(values, rviz_config):
    """Launch arguments of one program: {name: (default, description)} and the common ones."""
    values = {
        "dataset": ("euroc", "selects the config files: " + ", ".join(DATASETS)),
        "config_path": ("", "algorithm config (empty: the one of the dataset)"),
        "model_dir": (str(SOURCE / "output"), "folder with the ONNX models, the TensorRT engines are saved there"),
        **values,
        "rviz": ("true", "start RViz"),
        "rviz_config": (str(SHARE / "rviz" / rviz_config), "RViz config"),
    }
    return [DeclareLaunchArgument(k, default_value=v, description=d) for k, (v, d) in values.items()]


def program(executable, kind, strings, others=()):
    """Node of one program. strings: names of its string arguments; others: {name: type} of the other ones."""
    def create(context):
        def value(name):
            return LaunchConfiguration(name).perform(context)

        def config(key, folder, prefix):
            names = DATASETS.get(value("dataset"))
            if names is None:
                raise RuntimeError(f"unknown dataset '{value('dataset')}', choose one of: {', '.join(DATASETS)}")
            if key not in names:
                raise RuntimeError(f"there is no {folder} config for {value('dataset')}, set it explicitly")
            return str(SOURCE / "configs" / folder / f"{prefix}{names[key]}.yaml")

        # as strings also if they look like a number
        parameters = {name: ParameterValue(value(name), value_type=str) for name in (*strings, "model_dir")}
        parameters["config_path"] = value("config_path") or config(kind, FOLDERS[kind], kind + "_")
        if "camera_config_path" in strings and not value("camera_config_path"):
            parameters["camera_config_path"] = config("camera", "camera", "")
        for name, value_type in dict(others).items():
            parameters[name] = ParameterValue(LaunchConfiguration(name), value_type=value_type)
        # after Ctrl+C the maps are still saved, do not kill the node after a few seconds
        return [Node(package="air_slam_ros2", executable=executable, output="screen", emulate_tty=True,
                     parameters=[parameters], sigterm_timeout="600", sigkill_timeout="600")]

    return [
        OpaqueFunction(function=create),
        Node(package="rviz2", executable="rviz2", arguments=["-d", LaunchConfiguration("rviz_config")],
             condition=IfCondition(LaunchConfiguration("rviz"))),
    ]
