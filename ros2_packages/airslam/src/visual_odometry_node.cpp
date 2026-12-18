#include <algorithm>
#include <cstdlib>
#include <deque>
#include <exception>
#include <memory>
#include <string>

#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <yaml-cpp/yaml.h>

#include "apps.h"
#include "map_builder.h"
#include "node_utils.h"
#include "read_configs.h"
#include "ros2_publisher.h"

namespace {

// Feeds the map builder with stereo images and IMU data from topics. A topic that ends with /compressed has the type
// sensor_msgs/CompressedImage, the other image topics sensor_msgs/Image. All callbacks run in one thread.
class StereoImuInput{
public:
  StereoImuInput(rclcpp::Node& node, MapBuilder& map_builder, const YAML::Node& camera_config): 
      _logger(node.get_logger()), _map_builder(map_builder),
      _image_size(camera_config["image_width"].as<int>(), camera_config["image_height"].as<int>()){
    // a topic is taken from the parameter or else from the camera file
    auto get_topic = [&](const std::string& name){
      std::string topic = GetStringParameter(node, name);
      if(topic.empty() && camera_config[name]) topic = camera_config[name].as<std::string>();
      if(topic.empty()) throw std::runtime_error("set the parameter " + name + " (or dataroot to read a dataset)");
      RCLCPP_INFO(_logger, "%s: %s", name.c_str(), topic.c_str());
      return topic;
    };

    _sync_tolerance_ns = static_cast<int64_t>(node.declare_parameter<double>("sync_tolerance", 0.005) * 1e9);
    _image_queue_size = std::max<int>(1, node.declare_parameter<int>("image_queue_size", 20));
    // best effort receives from reliable and from best-effort publishers
    const rclcpp::QoS image_qos = rclcpp::SensorDataQoS().keep_last(_image_queue_size);
    const std::string topics[2] = {get_topic("left_image_topic"), get_topic("right_image_topic")};
    for(int i = 0; i < 2; i++){
      const std::string suffix = "/compressed";
      const std::string& topic = topics[i];
      if(topic.size() > suffix.size() && topic.compare(topic.size() - suffix.size(), suffix.size(), suffix) == 0){
        _image_subs[i] = node.create_subscription<sensor_msgs::msg::CompressedImage>(topic, image_qos,
            [this, i](sensor_msgs::msg::CompressedImage::ConstSharedPtr msg){
              AddImage(i, {ToNanoseconds(msg->header.stamp), nullptr, msg});
            });
      }else{
        _image_subs[i] = node.create_subscription<sensor_msgs::msg::Image>(topic, image_qos,
            [this, i](sensor_msgs::msg::Image::ConstSharedPtr msg){
              AddImage(i, {ToNanoseconds(msg->header.stamp), msg, nullptr});
            });
      }
    }

    _use_imu = map_builder.UseIMU();
    if(_use_imu){
      _imu_sub = node.create_subscription<sensor_msgs::msg::Imu>(get_topic("imu_topic"), 
          rclcpp::SensorDataQoS().keep_last(5000),
          [this](sensor_msgs::msg::Imu::ConstSharedPtr msg){ AddImu(*msg); });
    }
  }

  void PrintSummary(){
    RCLCPP_INFO(_logger, "processed %zu stereo images; not used: %zu images without partner, %zu pairs without IMU data, "
        "%zu bad images", _frame_index, _num_unpaired, _num_without_imu, _num_bad);
  }

private:
  struct StampedImage{
    int64_t time;  // ns
    sensor_msgs::msg::Image::ConstSharedPtr raw;
    sensor_msgs::msg::CompressedImage::ConstSharedPtr compressed;
  };

  static int64_t ToNanoseconds(const builtin_interfaces::msg::Time& stamp){
    return static_cast<int64_t>(stamp.sec) * 1000000000LL + stamp.nanosec;
  }

  // the same rounding for images and IMU data: they can have equal time stamps
  static double ToSeconds(int64_t time){
    return static_cast<double>(time / 1000000000LL) + static_cast<double>(time % 1000000000LL) * 1e-9;
  }

  void AddImage(int camera, StampedImage image){
    _images[camera].push_back(std::move(image));
    while(_images[camera].size() > static_cast<size_t>(_image_queue_size)){
      _images[camera].pop_front();
      _num_unpaired++;
    }
    ProcessImages();
  }

  void AddImu(const sensor_msgs::msg::Imu& msg){
    ImuData data;
    data.timestamp = ToSeconds(ToNanoseconds(msg.header.stamp));
    data.gyr << msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z;
    data.acc << msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z;
    if(!_imu_data.empty() && data.timestamp <= _imu_data.back().timestamp){
      RCLCPP_WARN_ONCE(_logger, "IMU data that is not in order is ignored");
      return;
    }
    _imu_data.push_back(data);
    ProcessImages();
  }

  void ProcessImages(){
    std::deque<StampedImage>& left = _images[0];
    std::deque<StampedImage>& right = _images[1];
    while(!left.empty() && !right.empty()){
      const int64_t dt = left.front().time - right.front().time;
      if(std::llabs(dt) > _sync_tolerance_ns){
        (dt < 0 ? left : right).pop_front();
        _num_unpaired++;
        continue;
      }

      InputDataPtr data = std::make_shared<InputData>();
      data->time = ToSeconds(left.front().time);
      if(_use_imu){
        // the same data as in Dataset: from the last measurement up to the previous image to the first one after this image
        if(_imu_data.empty() || _imu_data.back().timestamp <= data->time) return;
        if(_frame_index == 0 && _imu_data.front().timestamp > data->time){
          left.pop_front();
          right.pop_front();
          _num_without_imu++;
          continue;
        }
        for(const ImuData& imu : _imu_data){
          data->batch_imu_data.push_back(imu);
          if(imu.timestamp > data->time) break;
        }
      }

      data->image_left = ToGray(left.front());
      data->image_right = ToGray(right.front());
      left.pop_front();
      right.pop_front();
      if(data->image_left.empty() || data->image_right.empty()){
        _num_bad++;
        continue;
      }
      // keep the last measurement up to this image, the next interval starts there
      while(_use_imu && _imu_data.size() > 1 && _imu_data[1].timestamp <= data->time) _imu_data.pop_front();
      data->index = _frame_index++;
      _map_builder.AddInput(data);  // waits while the buffers of the map builder are full
    }
  }

  // empty: the image cannot be used
  cv::Mat ToGray(const StampedImage& image){
    cv::Mat gray;
    try{
      if(image.raw){
        gray = cv_bridge::toCvCopy(image.raw, "mono8")->image;
      }else{
        gray = cv::imdecode(image.compressed->data, cv::IMREAD_GRAYSCALE);
      }
    }catch(const std::exception& e){
      RCLCPP_ERROR_ONCE(_logger, "cannot read an image: %s", e.what());
      return cv::Mat();
    }
    if(gray.size() != _image_size){
      RCLCPP_ERROR_ONCE(_logger, "image size %dx%d, but %dx%d in the camera file", gray.cols, gray.rows, 
          _image_size.width, _image_size.height);
      return cv::Mat();
    }
    return gray;
  }

  rclcpp::Logger _logger;
  MapBuilder& _map_builder;
  cv::Size _image_size;
  bool _use_imu;
  int64_t _sync_tolerance_ns;
  int _image_queue_size;

  rclcpp::SubscriptionBase::SharedPtr _image_subs[2];
  rclcpp::SubscriptionBase::SharedPtr _imu_sub;
  std::deque<StampedImage> _images[2];
  std::deque<ImuData> _imu_data;

  size_t _frame_index = 0;
  size_t _num_unpaired = 0;
  size_t _num_without_imu = 0;
  size_t _num_bad = 0;
};

int Run(rclcpp::Node::SharedPtr node){
  VisualOdometryConfigs configs(GetFileParameter(*node, "config_path"), GetStringParameter(*node, "model_dir"));
  configs.camera_config_path = GetFileParameter(*node, "camera_config_path");
  configs.saving_dir = GetStringParameter(*node, "saving_dir");
  configs.dataroot = GetStringParameter(*node, "dataroot");
  PublisherPtr publisher = std::make_shared<Ros2Publisher>(configs.ros_publisher_config, node);

  if(!configs.dataroot.empty()){
    return RunVisualOdometryApp(configs, publisher, []{ return rclcpp::ok(); });
  }

  MapBuilder map_builder(configs, publisher);
  {
    StereoImuInput input(*node, map_builder, YAML::LoadFile(configs.camera_config_path));
    RCLCPP_INFO(node->get_logger(), "waiting for images, stop with Ctrl+C to save the map");
    rclcpp::spin(node);
    input.PrintSummary();
  }
  return FinishMapping(map_builder, configs.saving_dir);
}

}  // namespace

int main(int argc, char **argv){
  rclcpp::init(argc, argv);
  int result = 1;
  {
    auto node = std::make_shared<rclcpp::Node>("visual_odometry");
    try{
      result = Run(node);
    }catch(const std::exception& e){
      RCLCPP_ERROR(node->get_logger(), "%s", e.what());
    }
  }
  rclcpp::shutdown();
  return result;
}
