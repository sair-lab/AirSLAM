#include "ros2_publisher.h"

#include <cmath>

#include <cv_bridge/cv_bridge.h>
#include <Eigen/Geometry>
#include <geometry_msgs/msg/transform_stamped.hpp>

#include "utils.h"

namespace {

typedef visualization_msgs::msg::Marker Marker;

rclcpp::Time ToRosTime(double seconds){
  return rclcpp::Time(static_cast<int64_t>(std::llround(seconds * 1e9)));
}

geometry_msgs::msg::Pose ToPose(const Eigen::Matrix4d& T){
  geometry_msgs::msg::Pose pose;
  pose.position.x = T(0, 3);
  pose.position.y = T(1, 3);
  pose.position.z = T(2, 3);
  Eigen::Quaterniond q(T.block<3, 3>(0, 0));
  pose.orientation.x = q.x();
  pose.orientation.y = q.y();
  pose.orientation.z = q.z();
  pose.orientation.w = q.w();
  return pose;
}

geometry_msgs::msg::Point ToPoint(double x, double y, double z){
  geometry_msgs::msg::Point point;
  point.x = x;
  point.y = y;
  point.z = z;
  return point;
}

std_msgs::msg::ColorRGBA Color(float r, float g, float b, float a){
  std_msgs::msg::ColorRGBA color;
  color.r = r;
  color.g = g;
  color.b = b;
  color.a = a;
  return color;
}

Marker MakeMarker(int type, const std_msgs::msg::ColorRGBA& color){
  Marker marker;
  marker.header.frame_id = "map";
  marker.type = type;
  marker.pose.orientation.w = 1.0;
  marker.color = color;
  return marker;
}

template <typename T>
bool HasSubscriber(const T& publisher){
  return publisher->get_subscription_count() > 0;
}

}  // namespace

Ros2Publisher::Ros2Publisher(const RosPublisherConfig& ros_publisher_config, rclcpp::Node::SharedPtr node): 
    _config(ros_publisher_config), _node(node){
  if(_config.feature){
    _ros_feature_pub = _node->create_publisher<sensor_msgs::msg::Image>(_config.feature_topic, 10);
    _feature_publisher.Register([this](const FeatureMessgaeConstPtr& message){ SendFeature(*message); });
    _feature_publisher.Start();
  }

  if(_config.frame_pose){
    _ros_frame_pose_pub = _node->create_publisher<geometry_msgs::msg::PoseStamped>(_config.frame_pose_topic, 10);
    _pub_latest_odometry = _node->create_publisher<nav_msgs::msg::Odometry>(_config.frame_odometry_topic, 1000);
    _tf_broadcaster = std::make_unique<tf2_ros::TransformBroadcaster>(_node);
    _frame_pose_publisher.Register([this](const FramePoseMessageConstPtr& message){ SendFramePose(*message); });
    _frame_pose_publisher.Start();
  }

  if(_config.keyframe){
    _ros_keyframe_pub = _node->create_publisher<geometry_msgs::msg::PoseArray>(_config.keyframe_topic, 10);
    _ros_path_pub = _node->create_publisher<nav_msgs::msg::Path>(_config.path_topic, 10);
    _ros_keyframe_array.header.frame_id = "map";
    _ros_path.header.frame_id = "map";
    _keyframe_publisher.Register([this](const KeyframeMessageConstPtr& message){ SendKeyframe(*message); });
    _keyframe_publisher.Start();
  }

  if(_config.map){
    _ros_map_pub = _node->create_publisher<sensor_msgs::msg::PointCloud>(_config.map_topic, 1);
    _ros_mappoints.header.frame_id = "map";
    _map_publisher.Register([this](const MapMessageConstPtr& message){ SendMap(*message); });
    _map_publisher.Start();

    _ros_mapline_pub = _node->create_publisher<Marker>(_config.mapline_topic, 1);
    _ros_maplines = MakeMarker(Marker::LINE_LIST, Color(0, 0, 1, 1));
    _ros_maplines.scale.x = 0.05;
    _mapline_publisher.Register([this](const MapLineMessageConstPtr& message){ SendMapLine(*message); });
    _mapline_publisher.Start();
  }

  if(_config.reloc){
    _ros_reloc_traj_pub = _node->create_publisher<Marker>(_config.reloc_topic + "/trajectory", 1);
    _ros_reloc_pose_pub = _node->create_publisher<geometry_msgs::msg::PoseStamped>(_config.reloc_topic + "/pose", 10);
    _ros_reloc_mpts_pub = _node->create_publisher<Marker>(_config.reloc_topic + "/matches", 1);
    _ros_reloc_traj = MakeMarker(Marker::SPHERE_LIST, Color(0, 1, 0, 0.5));
    _reloc_publisher.Register([this](const RelocMessageConstPtr& message){ SendReloc(*message); });
    _reloc_publisher.Start();
  }
}

void Ros2Publisher::SendFeature(const FeatureMessgae& message){
  if(!HasSubscriber(_ros_feature_pub)) return;

  cv::Mat result = DrawFeatures(message.image, message.keypoints, message.lines, true);
  if(message.fm_type != FeatureMessgaeType::RelocFeature){
    const int cols = result.cols;
    result = DrawMatches(message.key_image, result, message.keyframe_keypoints, message.keypoints, message.matches);
    cv::copyMakeBorder(result, result, 50, 0, 0, 0, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0, 255));
    auto put_text = [&result](const std::string& text, int x){
      cv::putText(result, text, cv::Point(x, 30), cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(0, 0, 255), 2);
    };
    put_text("Feature Detection", 10);
    put_text("Keyframe Num : " + std::to_string(message.keyfrmae_id), 10 + cols);
    put_text("Current Frame Id: " + std::to_string(message.frame_id), 10 + cols * 2);
  }

  sensor_msgs::msg::Image::SharedPtr image = cv_bridge::CvImage(std_msgs::msg::Header(), "bgr8", result).toImageMsg();
  image->header.stamp = ToRosTime(message.time);
  image->header.frame_id = "camera";
  _ros_feature_pub->publish(*image);
}

void Ros2Publisher::SendFramePose(const FramePoseMessage& message){
  geometry_msgs::msg::PoseStamped pose_stamped;
  pose_stamped.header.stamp = ToRosTime(message.time);
  pose_stamped.header.frame_id = "map";
  pose_stamped.pose = ToPose(message.pose);
  _ros_frame_pose_pub->publish(pose_stamped);

  nav_msgs::msg::Odometry odometry;
  odometry.header = pose_stamped.header;
  odometry.child_frame_id = "camera";
  odometry.pose.pose = pose_stamped.pose;
  _pub_latest_odometry->publish(odometry);

  geometry_msgs::msg::TransformStamped transform;
  transform.header = pose_stamped.header;
  transform.child_frame_id = "camera";
  transform.transform.translation.x = message.pose(0, 3);
  transform.transform.translation.y = message.pose(1, 3);
  transform.transform.translation.z = message.pose(2, 3);
  transform.transform.rotation = pose_stamped.pose.orientation;
  _tf_broadcaster->sendTransform(transform);
}

void Ros2Publisher::SendKeyframe(const KeyframeMessage& message){
  std::lock_guard<std::mutex> lock(_mutex);
  _ros_keyframe_array.header.stamp = ToRosTime(message.time);
  _ros_path.header.stamp = _ros_keyframe_array.header.stamp;

  for(size_t i = 0; i < message.ids.size(); i++){
    geometry_msgs::msg::PoseStamped pose_stamped;
    pose_stamped.header.stamp = ToRosTime(message.times[i]);
    pose_stamped.header.frame_id = "map";
    pose_stamped.pose = ToPose(message.poses[i]);

    auto result = _keyframe_id_to_index.emplace(message.ids[i], _ros_path.poses.size());
    if(result.second){
      _ros_keyframe_array.poses.push_back(pose_stamped.pose);
      _ros_path.poses.push_back(pose_stamped);
    }else{
      _ros_keyframe_array.poses[result.first->second] = pose_stamped.pose;
      _ros_path.poses[result.first->second] = pose_stamped;
    }
  }
  if(HasSubscriber(_ros_keyframe_pub)) _ros_keyframe_pub->publish(_ros_keyframe_array);
  if(HasSubscriber(_ros_path_pub)) _ros_path_pub->publish(_ros_path);
}

void Ros2Publisher::SendMap(const MapMessage& message){
  std::lock_guard<std::mutex> lock(_mutex);
  _ros_mappoints.header.stamp = ToRosTime(message.time);

  for(size_t i = 0; i < message.ids.size(); i++){
    geometry_msgs::msg::Point32 point;
    point.x = message.points[i](0);
    point.y = message.points[i](1);
    point.z = message.points[i](2);
    auto result = _mappoint_id_to_index.emplace(message.ids[i], _ros_mappoints.points.size());
    if(result.second){
      _ros_mappoints.points.push_back(point);
    }else{
      _ros_mappoints.points[result.first->second] = point;
    }
  }
  if(HasSubscriber(_ros_map_pub)) _ros_map_pub->publish(_ros_mappoints);
}

void Ros2Publisher::SendMapLine(const MapLineMessage& message){
  std::lock_guard<std::mutex> lock(_mutex);
  _ros_maplines.header.stamp = ToRosTime(message.time);

  for(size_t i = 0; i < message.ids.size(); i++){
    const Vector6d& line = message.lines[i];
    auto result = _mapline_id_to_index.emplace(message.ids[i], _ros_maplines.points.size());
    if(result.second){
      _ros_maplines.points.resize(_ros_maplines.points.size() + 2);
    }
    const int idx = result.first->second;
    _ros_maplines.points[idx] = ToPoint(line(0), line(1), line(2));
    _ros_maplines.points[idx + 1] = ToPoint(line(3), line(4), line(5));
  }
  if(HasSubscriber(_ros_mapline_pub)) _ros_mapline_pub->publish(_ros_maplines);
}

void Ros2Publisher::SendReloc(const RelocMessage& message){
  if(message.poses.empty()) return;
  const Eigen::Matrix4d& pose = message.poses.back();
  const rclcpp::Time stamp = ToRosTime(message.times.back());
  const geometry_msgs::msg::Point position = ToPoint(pose(0, 3), pose(1, 3), pose(2, 3));

  // trajectory
  _ros_reloc_traj.header.stamp = stamp;
  _ros_reloc_traj.scale.x = _ros_reloc_traj.scale.y = _ros_reloc_traj.scale.z = 0.8 * message.map_scale;
  _ros_reloc_traj.points.push_back(position);
  _ros_reloc_traj_pub->publish(_ros_reloc_traj);

  // current pose
  geometry_msgs::msg::PoseStamped pose_stamped;
  pose_stamped.header.stamp = stamp;
  pose_stamped.header.frame_id = "map";
  pose_stamped.pose = ToPose(pose);
  _ros_reloc_pose_pub->publish(pose_stamped);

  // matches
  Marker matches = MakeMarker(Marker::LINE_LIST, Color(0, 1, 0, 1));
  matches.header.stamp = stamp;
  matches.scale.x = 0.1 * message.map_scale;
  for(const Eigen::Vector3d& mappoint : message.mappoints){
    matches.points.push_back(position);
    matches.points.push_back(ToPoint(mappoint(0), mappoint(1), mappoint(2)));
  }
  _ros_reloc_mpts_pub->publish(matches);
}

void Ros2Publisher::PublishFeature(FeatureMessgaePtr feature_message){
  if(_config.feature) _feature_publisher.Publish(feature_message);
}

void Ros2Publisher::PublishFramePose(FramePoseMessagePtr frame_pose_message){
  if(_config.frame_pose) _frame_pose_publisher.Publish(frame_pose_message);
}

void Ros2Publisher::PublisheKeyframe(KeyframeMessagePtr keyframe_message){
  if(_config.keyframe) _keyframe_publisher.Publish(keyframe_message);
}

void Ros2Publisher::PublishMap(MapMessagePtr map_message){
  if(_config.map) _map_publisher.Publish(map_message);
}

void Ros2Publisher::PublishMapLine(MapLineMessagePtr mapline_message){
  if(_config.map) _mapline_publisher.Publish(mapline_message);
}

void Ros2Publisher::PubRelocResults(RelocMessagePtr reloc_message){
  if(_config.reloc) _reloc_publisher.Publish(reloc_message);
}

void Ros2Publisher::Clear(){
  std::lock_guard<std::mutex> lock(_mutex);
  _keyframe_id_to_index.clear();
  _ros_keyframe_array.poses.clear();
  _ros_path.poses.clear();

  _mappoint_id_to_index.clear();
  _ros_mappoints.points.clear();

  _mapline_id_to_index.clear();
  _ros_maplines.points.clear();
}

void Ros2Publisher::ShutDown(){
  if(_config.feature) _feature_publisher.ShutDown();
  if(_config.frame_pose) _frame_pose_publisher.ShutDown();
  if(_config.keyframe) _keyframe_publisher.ShutDown();
  if(_config.map){
    _map_publisher.ShutDown();
    _mapline_publisher.ShutDown();
  }
  if(_config.reloc) _reloc_publisher.ShutDown();
}
