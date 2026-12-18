#ifndef ROS2_PUBLISHER_H_
#define ROS2_PUBLISHER_H_

#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>

#include <geometry_msgs/msg/pose_array.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud.hpp>
#include <tf2_ros/transform_broadcaster.h>
#include <visualization_msgs/msg/marker.hpp>

#include "publisher.h"
#include "read_configs.h"
#include "thread_publisher.h"

// Same topics as the RosPublisher of the ROS 1 package. Images, paths and maps are only sent if somebody listens.
class Ros2Publisher : public Publisher{
public:
  Ros2Publisher(const RosPublisherConfig& ros_publisher_config, rclcpp::Node::SharedPtr node);

  void PublishFeature(FeatureMessgaePtr feature_message) override;
  void PublishFramePose(FramePoseMessagePtr frame_pose_message) override;
  void PublisheKeyframe(KeyframeMessagePtr keyframe_message) override;
  void PublishMap(MapMessagePtr map_message) override;
  void PublishMapLine(MapLineMessagePtr mapline_message) override;
  void PubRelocResults(RelocMessagePtr reloc_message) override;

  void Clear() override;
  void ShutDown() override;

private:
  // run in the threads of the publishers below
  void SendFeature(const FeatureMessgae& message);
  void SendFramePose(const FramePoseMessage& message);
  void SendKeyframe(const KeyframeMessage& message);
  void SendMap(const MapMessage& message);
  void SendMapLine(const MapLineMessage& message);
  void SendReloc(const RelocMessage& message);

  RosPublisherConfig _config;
  rclcpp::Node::SharedPtr _node;
  std::mutex _mutex;  // the accumulated messages below: publishing threads and Clear()

  // for publishing features
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr _ros_feature_pub;
  ThreadPublisher<FeatureMessgae> _feature_publisher;

  // for publishing frame
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr _ros_frame_pose_pub;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr _pub_latest_odometry;
  std::unique_ptr<tf2_ros::TransformBroadcaster> _tf_broadcaster;
  ThreadPublisher<FramePoseMessage> _frame_pose_publisher;

  // for publishing keyframes
  rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr _ros_keyframe_pub;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr _ros_path_pub;
  std::map<int, int> _keyframe_id_to_index;
  geometry_msgs::msg::PoseArray _ros_keyframe_array;
  nav_msgs::msg::Path _ros_path;
  ThreadPublisher<KeyframeMessage> _keyframe_publisher;

  // for publishing mappoints
  rclcpp::Publisher<sensor_msgs::msg::PointCloud>::SharedPtr _ros_map_pub;
  std::unordered_map<int, int> _mappoint_id_to_index;
  sensor_msgs::msg::PointCloud _ros_mappoints;
  ThreadPublisher<MapMessage> _map_publisher;

  // for publishing maplines
  rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr _ros_mapline_pub;
  std::unordered_map<int, int> _mapline_id_to_index;
  visualization_msgs::msg::Marker _ros_maplines;
  ThreadPublisher<MapLineMessage> _mapline_publisher;

  // for publishing relocalization results
  rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr _ros_reloc_traj_pub;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr _ros_reloc_pose_pub;
  rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr _ros_reloc_mpts_pub;
  visualization_msgs::msg::Marker _ros_reloc_traj;
  ThreadPublisher<RelocMessage> _reloc_publisher;
};

#endif  // ROS2_PUBLISHER_H_
