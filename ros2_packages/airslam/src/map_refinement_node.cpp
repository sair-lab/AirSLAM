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
    auto node = std::make_shared<rclcpp::Node>("map_refinement");
    try{
      MapRefinementConfigs configs(GetFileParameter(*node, "config_path"), GetStringParameter(*node, "model_dir"));
      MapRefinementAppOptions options;
      options.map_root = GetStringParameter(*node, "map_root");
      options.voc_path = GetStringParameter(*node, "voc_path");
      options.breakpoint = node->declare_parameter<int>("breakpoint", 0);
      result = RunMapRefinementApp(configs, options, std::make_shared<Ros2Publisher>(configs.ros_publisher_config, node));
    }catch(const std::exception& e){
      RCLCPP_ERROR(node->get_logger(), "%s", e.what());
    }
  }
  rclcpp::shutdown();
  return result;
}
