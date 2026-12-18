#include <exception>

#include <rclcpp/rclcpp.hpp>

#include "apps.h"
#include "node_utils.h"
#include "read_configs.h"
#include "ros2_publisher.h"

int main(int argc, char **argv){
  rclcpp::init(argc, argv);
  int result = 1;
  {
    auto node = std::make_shared<rclcpp::Node>("relocalization");
    try{
      RelocalizationConfigs configs(GetFileParameter(*node, "config_path"), GetStringParameter(*node, "model_dir"));
      configs.camera_config_path = GetFileParameter(*node, "camera_config_path");
      configs.dataroot = GetStringParameter(*node, "dataroot");
      RelocalizationAppOptions options;
      options.map_root = GetStringParameter(*node, "map_root");
      options.voc_path = GetStringParameter(*node, "voc_path");
      options.traj_path = GetStringParameter(*node, "traj_path");
      if(options.traj_path.empty()) options.traj_path = ConcatenateFolderAndFileName(options.map_root, "relocalization.txt");
      result = RunRelocalizationApp(configs, options, std::make_shared<Ros2Publisher>(configs.ros_publisher_config, node),
          []{ return rclcpp::ok(); });
    }catch(const std::exception& e){
      RCLCPP_ERROR(node->get_logger(), "%s", e.what());
    }
  }
  rclcpp::shutdown();
  return result;
}
