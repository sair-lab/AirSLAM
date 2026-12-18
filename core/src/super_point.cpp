//
// Created by haoyuefan on 2021/9/22.
//
#include "super_point.h"
#include "stage_times.h"
#include "subpixel.h"
#include "feature_decoding.h"
#include "tensorrt_compat.h"
#include <utility>
#include <unordered_map>
#include <opencv2/opencv.hpp>

using namespace tensorrt_log;
using namespace tensorrt_buffer;

SuperPoint::SuperPoint(const SuperPointConfig &super_point_config): super_point_config_(super_point_config), engine_(nullptr) {
    setReportableSeverity(Logger::Severity::kINTERNAL_ERROR);
    // setReportableSeverity(Logger::Severity::kINTERNAL_ERROR);
}

bool SuperPoint::build() {
    if (!build_engine()) {
        return false;
    }
    for (auto &session : sessions_) {
        session.reset(new TensorRTSession(engine_));
        if (!session->Init()) {
            return false;
        }
    }
    return true;
}

bool SuperPoint::build_engine() {
    // cudaSetDevice(2);
    const char* raw_name = "scores_raw";
    if(deserialize_engine()){
        has_raw_scores_ = tensorrt_compat::GetBindingIndex(engine_.get(), raw_name) >= 0;
        if(!super_point_config_.subpixel || has_raw_scores_){
            return true;
        }
        // an engine from a model without scores_raw: rebuild it, the model may have it
        std::cout << "SuperPoint: " << super_point_config_.engine_file << " has no output scores_raw, rebuilding it from "
                  << super_point_config_.onnx_file << std::endl;
        engine_.reset();
    }
    auto builder = TensorRTUniquePtr<nvinfer1::IBuilder>(nvinfer1::createInferBuilder(gLogger.getTRTLogger()));
    if (!builder) {
        return false;
    }
    const auto explicit_batch = 1U << static_cast<uint32_t>(nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
    auto network = TensorRTUniquePtr<nvinfer1::INetworkDefinition>(builder->createNetworkV2(explicit_batch));
    if (!network) {
        return false;
    }
    auto config = TensorRTUniquePtr<nvinfer1::IBuilderConfig>(builder->createBuilderConfig());
    if (!config) {
        return false;
    }
    auto parser = TensorRTUniquePtr<nvonnxparser::IParser>(
            nvonnxparser::createParser(*network, gLogger.getTRTLogger()));
    if (!parser) {
        return false;
    }
    
    auto profile = builder->createOptimizationProfile();
    if (!profile) {
        return false;
    }
    profile->setDimensions(super_point_config_.input_tensor_names[0].c_str(),
                           nvinfer1::OptProfileSelector::kMIN, nvinfer1::Dims4(1, 1, 100, 100));
    profile->setDimensions(super_point_config_.input_tensor_names[0].c_str(),
                           nvinfer1::OptProfileSelector::kOPT, nvinfer1::Dims4(1, 1, 500, 500));
    profile->setDimensions(super_point_config_.input_tensor_names[0].c_str(),
                           nvinfer1::OptProfileSelector::kMAX, nvinfer1::Dims4(1, 1, 1500, 1500));
    config->addOptimizationProfile(profile);
    
    auto constructed = construct_network(builder, network, config, parser);
    if (!constructed) {
        return false;
    }
    auto profile_stream = makeCudaStream();
    if (!profile_stream) {
        return false;
    }
    config->setProfileStream(*profile_stream);
    TensorRTUniquePtr<nvinfer1::IHostMemory> plan{builder->buildSerializedNetwork(*network, *config)};
    if (!plan) {
        return false;
    }
    TensorRTUniquePtr<nvinfer1::IRuntime> runtime{nvinfer1::createInferRuntime(gLogger.getTRTLogger())};
    if (!runtime) {
        return false;
    }
    engine_ = std::shared_ptr<nvinfer1::ICudaEngine>(runtime->deserializeCudaEngine(plan->data(), plan->size()));
    if (!engine_) {
        return false;
    }
    save_engine();
    ASSERT(network->getNbInputs() == 1);
    ASSERT(network->getNbOutputs() >= 2);
    has_raw_scores_ = tensorrt_compat::GetBindingIndex(engine_.get(), raw_name) >= 0;
    if(super_point_config_.subpixel && !has_raw_scores_){
        std::cout << "SuperPoint: " << super_point_config_.onnx_file << " has no output scores_raw "
                  << "(scripts/fix_superpoint_onnx.py), the keypoints stay at integer pixels" << std::endl;
    }
    return true;
}

bool SuperPoint::construct_network(TensorRTUniquePtr<nvinfer1::IBuilder> &builder,
                                   TensorRTUniquePtr<nvinfer1::INetworkDefinition> &network,
                                   TensorRTUniquePtr<nvinfer1::IBuilderConfig> &config,
                                   TensorRTUniquePtr<nvonnxparser::IParser> &parser) const {
    auto parsed = parser->parseFromFile(super_point_config_.onnx_file.c_str(),
                                        static_cast<int>(gLogger.getReportableSeverity()));
    if (!parsed) {
        return false;
    }
    // config->setMaxWorkspaceSize(512_MiB);
    config->setFlag(nvinfer1::BuilderFlag::kFP16);
    enableDLA(builder.get(), config.get(), super_point_config_.dla_core);
    return true;
}


bool SuperPoint::infer(const cv::Mat &image_, Eigen::Matrix<float, 259, Eigen::Dynamic> &features, int session_id) {
    TensorRTSession &session = *sessions_[session_id];
    StageTimes::Clock::time_point t = StageTimes::Clock::now();

    int width = 512, height = 512;
    float w_scale = 1.f, h_scale = 1.f;
    cv::Mat image;
    if(super_point_config_.native_size){
        // image pixels; the network needs a multiple of 8, the last (at most 7) rows / columns are cropped
        width = image_.cols / 8 * 8;
        height = image_.rows / 8 * 8;
        image = image_(cv::Rect(0, 0, width, height));
    }else{
        cv::resize(image_, image, cv::Size(width, height));
        w_scale = (float)image_.cols / width;
        h_scale = (float)image_.rows / height;
    }

    const std::string &input_name = super_point_config_.input_tensor_names[0];
    if (!session.SetInputShape(input_name, nvinfer1::Dims4(1, 1, height, width))) {
        return false;
    }
    ImageToFloat(image, session.Input(input_name));
    t = GlobalStageTimes().Lap("superpoint.input", t);

    const bool use_raw_scores = super_point_config_.subpixel && has_raw_scores_;
    if (!session.Run(has_raw_scores_ && !use_raw_scores ? "scores_raw" : "")) {
        return false;
    }
    t = GlobalStageTimes().Lap("superpoint.execute", t);

    DetectKeypoints(session.Output(super_point_config_.output_tensor_names[0]), features, height, width, 
        super_point_config_.keypoint_threshold, super_point_config_.remove_borders, super_point_config_.max_keypoints);
    if(use_raw_scores) RefineKeypointsSubpixel(session.Output("scores_raw"), height, width, features);
    SampleDescriptors(session.Output(super_point_config_.output_tensor_names[1]), features, height / 8, width / 8, 8);
    features.row(1) *= w_scale;
    features.row(2) *= h_scale;
    GlobalStageTimes().Lap("superpoint.postprocess", t);
    return true;
}

void SuperPoint::save_engine() {
    if (super_point_config_.engine_file.empty()) return;
    if (engine_ != nullptr) {
        nvinfer1::IHostMemory *data = engine_->serialize();
        std::ofstream file(super_point_config_.engine_file, std::ios::binary);
        if (!file) return;
        file.write(reinterpret_cast<const char *>(data->data()), data->size());
    }
}

bool SuperPoint::deserialize_engine() {
    std::ifstream file(super_point_config_.engine_file.c_str(), std::ios::binary);
    if (file.is_open()) {
        file.seekg(0, std::ifstream::end);
        size_t size = file.tellg();
        file.seekg(0, std::ifstream::beg);
        char *model_stream = new char[size];
        file.read(model_stream, size);
        file.close();
	nvinfer1::IRuntime *runtime = nvinfer1::createInferRuntime(gLogger);
        // if (runtime == nullptr) return false;
        if (runtime == nullptr) {
            delete[] model_stream;
            return false;
        }
        engine_ = std::shared_ptr<nvinfer1::ICudaEngine>(runtime->deserializeCudaEngine(model_stream, size));
        delete[] model_stream;
        if (engine_ == nullptr) return false;
        return true;
    }
    return false;
}