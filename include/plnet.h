#ifndef PLNET_PLNET_H
#define PLNET_PLNET_H

#include <NvInfer.h>

#include <Eigen/Core>
#include <map>
#include <memory>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

#include "read_configs.h"
#include "tensorrt_compat.h"

// PLNet runs as one TensorRT engine built from output/plnet.onnx (see scripts/merge_plnet_onnx.py). The engine has
// outputs whose size depends on the data (the detected lines), which needs TensorRT >= 8.6
// (AIRSLAM_PLNET_SUPPORTED). With an older TensorRT, FeatureDetector uses SuperPoint for all frames.
#if AIRSLAM_PLNET_SUPPORTED

class PLNet {
 public:
  PLNet(PLNetConfig& plnet_config);
  ~PLNet();

  bool build();

  bool infer(const cv::Mat &image, Eigen::Matrix<float, 259, Eigen::Dynamic> &features,
      std::vector<Eigen::Vector4d>& lines, Eigen::Matrix<float, 259, Eigen::Dynamic>& junctions, bool junction_detection = false);

 private:
  // device memory of one engine output; TensorRT asks for it once the output size is known
  class OutputBuffer : public nvinfer1::IOutputAllocator {
   public:
    ~OutputBuffer() override;
#if NV_TENSORRT_MAJOR >= 10
    void* reallocateOutputAsync(char const* name, void* current, uint64_t size, uint64_t alignment,
                                cudaStream_t stream) noexcept override;
#else
    void* reallocateOutput(char const* name, void* current, uint64_t size, uint64_t alignment) noexcept override;
#endif
    void notifyShape(char const* name, nvinfer1::Dims const& dims) noexcept override;
    size_t Volume() const;

    void* device = nullptr;
    uint64_t capacity = 0;
    nvinfer1::Dims dims{};
    std::vector<float> host;
  };

  PLNetConfig plnet_config_;

  std::unique_ptr<nvinfer1::IRuntime> runtime_;
  std::unique_ptr<nvinfer1::ICudaEngine> engine_;
  std::unique_ptr<nvinfer1::IExecutionContext> context_;
  cudaStream_t stream_ = nullptr;
  void* input_device_ = nullptr;
  std::vector<float> input_host_;
  std::map<std::string, std::unique_ptr<OutputBuffer>> outputs_;

  int input_width;
  int input_height;
  int resized_width;
  int resized_height;

  float w_scale;
  float h_scale;

  bool build_engine();
  bool load_engine();
  bool HasOutput(const char* name) const;

  bool process_image(const cv::Mat &image);

  bool process_output(Eigen::Matrix<float, 259, Eigen::Dynamic> &features,
      std::vector<Eigen::Vector4d>& lines, Eigen::Matrix<float, 259, Eigen::Dynamic>& junctions, bool junction_detection);

  bool keypoints_decoder(const float* scores, const float* descriptors, Eigen::Matrix<float, 259, Eigen::Dynamic> &features);

  bool junction_detector(const float* scores, const float* descriptors,
      std::vector<std::vector<bool>>& junction_map, Eigen::Matrix<float, 259, Eigen::Dynamic> &junctions);

  std::vector<size_t> sort_indexes(std::vector<float> &data);
  int clip(int val, int max);

  void detect_point(const float* heat_map, Eigen::Matrix<float, 259, Eigen::Dynamic>& features, int h, int w, float threshold, int border, int top_k);

  void extract_descriptors(const float *descriptors, Eigen::Matrix<float, 259, Eigen::Dynamic> &features, int h, int w, int s);
};

typedef std::shared_ptr<PLNet> PLNetPtr;

#endif  // AIRSLAM_PLNET_SUPPORTED
#endif  // PLNET_PLNET_H
