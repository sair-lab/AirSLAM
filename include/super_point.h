//
// Created by haoyuefan on 2021/9/22.
//

#ifndef SUPER_POINT_H_
#define SUPER_POINT_H_

#include <string>
#include <memory>
#include <Eigen/Core>
#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <opencv2/opencv.hpp>

#include "3rdparty/tensorrtbuffer/include/buffers.h"
#include "read_configs.h"
#include "tensorrt_session.h"

using tensorrt_buffer::TensorRTUniquePtr;

class SuperPoint {
public:
    explicit SuperPoint(const SuperPointConfig &super_point_config);

    bool build();

    // Calls with different sessions (0 or 1) can run at the same time in different threads.
    bool infer(const cv::Mat &image, Eigen::Matrix<float, 259, Eigen::Dynamic> &features, int session = 0);

    void save_engine();

    bool deserialize_engine();

private:
    SuperPointConfig super_point_config_;
    std::shared_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<TensorRTSession> sessions_[2];
    bool has_raw_scores_ = false;   // the engine has the output scores_raw (sub-pixel keypoints)

    bool build_engine();

    bool construct_network(TensorRTUniquePtr<nvinfer1::IBuilder> &builder,
                           TensorRTUniquePtr<nvinfer1::INetworkDefinition> &network,
                           TensorRTUniquePtr<nvinfer1::IBuilderConfig> &config,
                           TensorRTUniquePtr<nvonnxparser::IParser> &parser) const;

};

typedef std::shared_ptr<SuperPoint> SuperPointPtr;

#endif //SUPER_POINT_H_
