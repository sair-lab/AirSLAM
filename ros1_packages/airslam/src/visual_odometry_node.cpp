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
  VisualOdometryConfigs configs(config_path, model_dir);
  ros::param::get("~dataroot", configs.dataroot);
  ros::param::get("~camera_config_path", configs.camera_config_path);
  ros::param::get("~saving_dir", configs.saving_dir);

  int result = RunVisualOdometryApp(configs, std::make_shared<RosPublisher>(configs.ros_publisher_config, nh), 
      []{ return ros::ok(); });
  ros::shutdown();
  return result;
}
