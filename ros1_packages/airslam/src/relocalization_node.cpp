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
  RelocalizationConfigs configs(config_path, model_dir);
  ros::param::get("~dataroot", configs.dataroot);
  ros::param::get("~camera_config_path", configs.camera_config_path);

  RelocalizationAppOptions options;
  ros::param::get("~map_root", options.map_root);
  ros::param::get("~voc_path", options.voc_path);
  ros::param::get("~traj_path", options.traj_path);

  int result = RunRelocalizationApp(configs, options, std::make_shared<RosPublisher>(configs.ros_publisher_config, nh), 
      []{ return ros::ok(); });
  ros::shutdown();
  return result;
}
