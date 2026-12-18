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
#include "tensorrt_session.h"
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

  // junctions / features: nullptr if they are not needed. Calls with different sessions (0 or 1) can run at the same
  // time in different threads.
  bool infer(const cv::Mat &image, Eigen::Matrix<float, 259, Eigen::Dynamic> *features,
      std::vector<Eigen::Vector4d>& lines, Eigen::Matrix<float, 259, Eigen::Dynamic> *junctions, int session = 0);

 private:
  // device memory of one engine output; TensorRT asks for it once the output size is known
  class OutputBuffer : public nvinfer1::IOutputAllocator {
   public:
#if NV_TENSORRT_MAJOR >= 10
    void* reallocateOutputAsync(char const* name, void* current, uint64_t size, uint64_t alignment,
                                cudaStream_t stream) noexcept override;
#else
    void* reallocateOutput(char const* name, void* current, uint64_t size, uint64_t alignment) noexcept override;
#endif
    void notifyShape(char const* name, nvinfer1::Dims const& dims) noexcept override;
    size_t Volume() const;

    TensorBuffer buffer;
    nvinfer1::Dims dims{};
  };

  // execution context with its own CUDA stream and buffers
  struct Session {
    ~Session();
    std::unique_ptr<nvinfer1::IExecutionContext> context;
    cudaStream_t stream = nullptr;
    TensorBuffer input;
    std::map<std::string, std::unique_ptr<OutputBuffer>> outputs;
  };

  PLNetConfig plnet_config_;

  std::unique_ptr<nvinfer1::IRuntime> runtime_;
  std::unique_ptr<nvinfer1::ICudaEngine> engine_;
  Session sessions_[2];

  int resized_width;
  int resized_height;

  bool build_engine();
  bool load_engine();
  bool init_session(Session& session);
  bool HasOutput(const char* name) const;

  void extract_lines(Session& session, std::vector<Eigen::Vector4d>& lines, std::vector<std::vector<bool>>* junction_map);

  void junction_detector(const float* scores, const float* descriptors,
      const std::vector<std::vector<bool>>& junction_map, Eigen::Matrix<float, 259, Eigen::Dynamic> &junctions);
};

typedef std::shared_ptr<PLNet> PLNetPtr;

#endif  // AIRSLAM_PLNET_SUPPORTED
#endif  // PLNET_PLNET_H
