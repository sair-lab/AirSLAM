//
// Created by haoyuefan on 2021/9/22.
//

#ifndef LIGHT_GLUE_H_
#define LIGHT_GLUE_H_

#include <string>
#include <memory>
#include <NvInfer.h>
#include <Eigen/Core>
#include <NvOnnxParser.h>
#include <opencv2/opencv.hpp>


#include "3rdparty/tensorrtbuffer/include/buffers.h"
#include "read_configs.h"
#include "tensorrt_session.h"

using tensorrt_buffer::TensorRTUniquePtr;

class SuperPointLightGlue {
public:
    SuperPointLightGlue() {};
    explicit SuperPointLightGlue(const PointMatcherConfig &lightglue_config);

    bool build();

    // features: score (not used), normalized keypoint, descriptor
    // Calls with different sessions (0 or 1) can run at the same time in different threads.
    bool infer(const Eigen::Matrix<float, 259, Eigen::Dynamic> &features0,
               const Eigen::Matrix<float, 259, Eigen::Dynamic> &features1,
               Eigen::Matrix<int, Eigen::Dynamic, 2> &matches_index,
               Eigen::Matrix<float, Eigen::Dynamic, 1> &matches_score, int session = 0);

    void save_engine();

    bool deserialize_engine();

private:
    PointMatcherConfig lightglue_config_;
    std::shared_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<TensorRTSession> sessions_[2];

    bool build_engine();

    bool construct_network(TensorRTUniquePtr<nvinfer1::IBuilder> &builder,
                           TensorRTUniquePtr<nvinfer1::INetworkDefinition> &network,
                           TensorRTUniquePtr<nvinfer1::IBuilderConfig> &config,
                           TensorRTUniquePtr<nvonnxparser::IParser> &parser) const;

};

typedef std::shared_ptr<SuperPointLightGlue> SuperPointLightGluePtr;

#endif //LIGHT_GLUE_H_
