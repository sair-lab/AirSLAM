#include <ros/ros.h>

#include "apps.h"
#include "read_configs.h"
#include "ros_publisher.h"

int main(int argc, char **argv) {
  ros::init(argc, argv, "air_slam");
  ros::NodeHandle nh;

  std::string config_path, model_dir;
  ros::param::get("~config_path", config_path);
  ros::param::get("~model_dir", model_dir);
  MapRefinementConfigs configs(config_path, model_dir);

  MapRefinementAppOptions options;
  ros::param::get("~map_root", options.map_root);
  ros::param::get("~voc_path", options.voc_path);
  ros::param::get("~breakpoint", options.breakpoint);

  int result = RunMapRefinementApp(configs, options, std::make_shared<RosPublisher>(configs.ros_publisher_config, nh));
  ros::shutdown();
  return result;
}
