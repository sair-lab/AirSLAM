#include <opencv2/opencv.hpp>

#include "plnet.h"
#include "feature_detector.h"
#include "utils.h"

FeatureDetector::FeatureDetector(const PLNetConfig& plnet_config) : _plnet_config(plnet_config){
  // keyframe detector: PLNet if configured so, or by default when this TensorRT version can run it
#if AIRSLAM_PLNET_SUPPORTED
  _use_plnet = (_plnet_config.use_plnet != 0);
#else
  if(_plnet_config.use_plnet > 0){
    std::cout << "Error: plnet.use_plnet = 1, but this build has no PLNet (it needs TensorRT >= 8.6, found "
              << NV_TENSORRT_MAJOR << "." << NV_TENSORRT_MINOR << "). Set plnet.use_plnet to 0 or -1." << std::endl;
    exit(1);
  }
  _use_plnet = false;
#endif
  _use_superpoint = _plnet_config.use_superpoint || !_use_plnet;
  // native-size keypoints come from SuperPoint, on keyframes too
  _points_from_superpoint = _plnet_config.native_points && _use_plnet;
  std::cout << "Feature detector: keyframes " << (_use_plnet ? "PLNet (points and lines)" : "SuperPoint (points only, no lines)")
            << ", other frames " << (_use_superpoint ? "SuperPoint" : "PLNet")
            << (_plnet_config.native_points ? "; keypoints from SuperPoint at the image size" : "")
            << (_plnet_config.subpixel ? ", sub-pixel" : "") << std::endl;

  if(_use_superpoint || _points_from_superpoint){
    SuperPointConfig superpoint_config;
    superpoint_config.max_keypoints = plnet_config.max_keypoints;
    superpoint_config.keypoint_threshold = plnet_config.keypoint_threshold;
    superpoint_config.remove_borders = plnet_config.remove_borders;
    superpoint_config.subpixel = plnet_config.subpixel;
    superpoint_config.native_size = plnet_config.native_points;
    superpoint_config.dla_core = -1;

    superpoint_config.input_tensor_names.push_back("input");
    superpoint_config.output_tensor_names.push_back("scores");
    superpoint_config.output_tensor_names.push_back("descriptors");

    superpoint_config.onnx_file = plnet_config.superpoint_onnx;
    superpoint_config.engine_file = plnet_config.superpoint_engine;

    _superpoint = std::shared_ptr<SuperPoint>(new SuperPoint(superpoint_config));
    if (!_superpoint->build()){
      std::cout << "Error in SuperPoint building" << std::endl;
      exit(0);
    }
  }

#if AIRSLAM_PLNET_SUPPORTED
  if(_use_plnet){
    _plnet = std::shared_ptr<PLNet>(new PLNet(_plnet_config));
    if (!_plnet->build()){
      std::cout << "Error in PLNet building" << std::endl;
      exit(1);
    }
  }
#endif
}

bool FeatureDetector::DetectKeyframeFeatures(cv::Mat& image, Eigen::Matrix<float, 259, Eigen::Dynamic> &features,
    std::vector<Eigen::Vector4d>& lines, Eigen::Matrix<float, 259, Eigen::Dynamic>& junctions, bool junction_detection){
  lines.clear();
  junctions.resize(259, 0);
#if AIRSLAM_PLNET_SUPPORTED
  if(_use_plnet && _points_from_superpoint){
    // lines and junctions from PLNet (512x512), keypoints from SuperPoint at the image size
    Eigen::Matrix<float, 259, Eigen::Dynamic> plnet_points;
    if(!_plnet->infer(image, plnet_points, lines, junctions, junction_detection)) return false;
    return _superpoint->infer(image, features);
  }
  if(_use_plnet){
    return _plnet->infer(image, features, lines, junctions, junction_detection);
  }
#endif
  return _superpoint->infer(image, features);
}

bool FeatureDetector::Detect(cv::Mat& image, Eigen::Matrix<float, 259, Eigen::Dynamic> &features){
  bool good_infer = false;
  if(_use_superpoint){
    good_infer = _superpoint->infer(image, features);
  }else{
    std::vector<Eigen::Vector4d> lines;
    good_infer = Detect(image, features, lines);
  }


  if(!good_infer){
    std::cout << "Failed when extracting point features !" << std::endl;
  }
  return good_infer; 
}

bool FeatureDetector::Detect(cv::Mat& image, Eigen::Matrix<float, 259, Eigen::Dynamic> &features, 
    std::vector<Eigen::Vector4d>& lines){
  Eigen::Matrix<float, 259, Eigen::Dynamic> junctions;
  bool good_infer = DetectKeyframeFeatures(image, features, lines, junctions, false);
  if(!good_infer){
    std::cout << "Failed when extracting point features !" << std::endl;
  }
  return good_infer; 
}

bool FeatureDetector::Detect(cv::Mat& image, Eigen::Matrix<float, 259, Eigen::Dynamic> &features, 
    std::vector<Eigen::Vector4d>& lines, Eigen::Matrix<float, 259, Eigen::Dynamic>& junctions){
  bool good_infer = DetectKeyframeFeatures(image, features, lines, junctions, true);
  if(!good_infer){
    std::cout << "Failed when extracting point features !" << std::endl;
  }
  return good_infer; 
}

bool FeatureDetector::Detect(cv::Mat& image_left, cv::Mat& image_right, 
    Eigen::Matrix<float, 259, Eigen::Dynamic> & left_features, 
    Eigen::Matrix<float, 259, Eigen::Dynamic> & right_features){
  bool good_infer_left = Detect(image_left, left_features);
  bool good_infer_right = Detect(image_right, right_features);
  bool good_infer = good_infer_left & good_infer_right;
  if(!good_infer){
    std::cout << "Failed when extracting point features !" << std::endl;
  }
  return good_infer; 
}

bool FeatureDetector::Detect(cv::Mat& image_left, cv::Mat& image_right, 
    Eigen::Matrix<float, 259, Eigen::Dynamic> & left_features, 
    Eigen::Matrix<float, 259, Eigen::Dynamic> & right_features, 
    std::vector<Eigen::Vector4d>& left_lines, 
    std::vector<Eigen::Vector4d>& right_lines){
  bool good_infer_left = Detect(image_left, left_features, left_lines);
  bool good_infer_right = Detect(image_right, right_features, right_lines);
  bool good_infer = good_infer_left & good_infer_right;
  if(!good_infer){
    std::cout << "Failed when extracting point features !" << std::endl;
  }
  return good_infer; 
}

bool FeatureDetector::Detect(cv::Mat& image_left, cv::Mat& image_right, Eigen::Matrix<float, 259, Eigen::Dynamic> & left_features, 
    Eigen::Matrix<float, 259, Eigen::Dynamic> & right_features, std::vector<Eigen::Vector4d>& left_lines, 
    std::vector<Eigen::Vector4d>& right_lines, Eigen::Matrix<float, 259, Eigen::Dynamic>& junctions){
  bool good_infer_left = Detect(image_left, left_features, left_lines, junctions);
  bool good_infer_right = Detect(image_right, right_features, right_lines);

  bool good_infer = good_infer_left & good_infer_right;
  if(!good_infer){
    std::cout << "Failed when extracting point features !" << std::endl;
  }
  return good_infer; 
}
