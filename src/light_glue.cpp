//
// Created by haoyuefan on 2021/9/22.
//

#include "light_glue.h"

#include <cfloat>
#include <cstring>
#include <fstream>
#include <opencv2/opencv.hpp>
#include <unordered_map>
#include <utility>

using namespace tensorrt_log;
using namespace tensorrt_buffer;

SuperPointLightGlue::SuperPointLightGlue(const PointMatcherConfig &lightglue_config) : lightglue_config_(lightglue_config), engine_(nullptr) {
  setReportableSeverity(Logger::Severity::kINTERNAL_ERROR);
}

bool SuperPointLightGlue::build() {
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

bool SuperPointLightGlue::build_engine() {
  if (deserialize_engine()) {
    return true;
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

  auto parser = TensorRTUniquePtr<nvonnxparser::IParser>(nvonnxparser::createParser(*network, gLogger.getTRTLogger()));
  if (!parser) {
    return false;
  }

  auto profile = builder->createOptimizationProfile();
  if (!profile) {
    return false;
  }
  profile->setDimensions(lightglue_config_.input_tensor_names[0].c_str(), nvinfer1::OptProfileSelector::kMIN, nvinfer1::Dims3(1, 1, 2));
  profile->setDimensions(lightglue_config_.input_tensor_names[0].c_str(), nvinfer1::OptProfileSelector::kOPT, nvinfer1::Dims3(1, 512, 2));
  profile->setDimensions(lightglue_config_.input_tensor_names[0].c_str(), nvinfer1::OptProfileSelector::kMAX, nvinfer1::Dims3(1, 1024, 2));

  profile->setDimensions(lightglue_config_.input_tensor_names[1].c_str(), nvinfer1::OptProfileSelector::kMIN, nvinfer1::Dims3(1, 1, 2));
  profile->setDimensions(lightglue_config_.input_tensor_names[1].c_str(), nvinfer1::OptProfileSelector::kOPT, nvinfer1::Dims3(1, 512, 2));
  profile->setDimensions(lightglue_config_.input_tensor_names[1].c_str(), nvinfer1::OptProfileSelector::kMAX, nvinfer1::Dims3(1, 1024, 2));

  profile->setDimensions(lightglue_config_.input_tensor_names[2].c_str(), nvinfer1::OptProfileSelector::kMIN, nvinfer1::Dims3(1, 1, 256));
  profile->setDimensions(lightglue_config_.input_tensor_names[2].c_str(), nvinfer1::OptProfileSelector::kOPT, nvinfer1::Dims3(1, 512, 256));
  profile->setDimensions(lightglue_config_.input_tensor_names[2].c_str(), nvinfer1::OptProfileSelector::kMAX, nvinfer1::Dims3(1, 1024, 256));

  profile->setDimensions(lightglue_config_.input_tensor_names[3].c_str(), nvinfer1::OptProfileSelector::kMIN, nvinfer1::Dims3(1, 1, 256));
  profile->setDimensions(lightglue_config_.input_tensor_names[3].c_str(), nvinfer1::OptProfileSelector::kOPT, nvinfer1::Dims3(1, 512, 256));
  profile->setDimensions(lightglue_config_.input_tensor_names[3].c_str(), nvinfer1::OptProfileSelector::kMAX, nvinfer1::Dims3(1, 1024, 256));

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

  ASSERT(network->getNbInputs() == 4);
  return true;
}

bool SuperPointLightGlue::construct_network(TensorRTUniquePtr<nvinfer1::IBuilder> &builder, TensorRTUniquePtr<nvinfer1::INetworkDefinition> &network,
                                            TensorRTUniquePtr<nvinfer1::IBuilderConfig> &config, TensorRTUniquePtr<nvonnxparser::IParser> &parser) const {
  auto parsed = parser->parseFromFile(lightglue_config_.onnx_file.c_str(), static_cast<int>(gLogger.getReportableSeverity()));
  if (!parsed) {
    return false;
  }
  //    config->setMaxWorkspaceSize(512);
  config->setFlag(nvinfer1::BuilderFlag::kFP16);
  enableDLA(builder.get(), config.get(), lightglue_config_.dla_core);
  return true;
}

// mutual best matches; scores: log probabilities, row major
static void filter_matches(const float *scores, int rows, int cols, Eigen::Matrix<int, Eigen::Dynamic, 2> &matches_index, Eigen::Matrix<float, Eigen::Dynamic, 1> &matches_score,
                           float threshold = 0.1) {
  std::vector<int> row_best(rows, 0), col_best(cols, 0);
  std::vector<float> row_max(rows, -FLT_MAX), col_max(cols, -FLT_MAX);
  for (int row = 0; row < rows; ++row) {
    const float *row_scores = scores + static_cast<size_t>(row) * cols;
    for (int col = 0; col < cols; ++col) {
      const float score = row_scores[col];
      if (score > row_max[row]) {
        row_max[row] = score;
        row_best[row] = col;
      }
      if (score > col_max[col]) {
        col_max[col] = score;
        col_best[col] = row;
      }
    }
  }

  std::vector<std::pair<int, float>> matches;   // row, score
  for (int row = 0; row < rows; ++row) {
    if (col_best[row_best[row]] != row) continue;
    const float score = std::exp(row_max[row]);
    if (score > threshold) matches.emplace_back(row, score);
  }
  matches_index.resize(matches.size(), 2);
  matches_score.resize(matches.size(), 1);
  for (size_t i = 0; i < matches.size(); ++i) {
    matches_index(i, 0) = matches[i].first;
    matches_index(i, 1) = row_best[matches[i].first];
    matches_score(i) = matches[i].second;
  }
}

bool SuperPointLightGlue::infer(const Eigen::Matrix<float, 259, Eigen::Dynamic> &features0, const Eigen::Matrix<float, 259, Eigen::Dynamic> &features1,
                                Eigen::Matrix<int, Eigen::Dynamic, 2> &matches_index, Eigen::Matrix<float, Eigen::Dynamic, 1> &matches_score, int session_id) {
  TensorRTSession &session = *sessions_[session_id];
  const std::vector<std::string> &names = lightglue_config_.input_tensor_names;   // keypoints 0, 1, descriptors 0, 1
  const Eigen::Matrix<float, 259, Eigen::Dynamic> *features[2] = {&features0, &features1};
  for (int i = 0; i < 2; ++i) {
    const int num = features[i]->cols();
    if (!session.SetInputShape(names[i], nvinfer1::Dims3(1, num, 2)) || !session.SetInputShape(names[i + 2], nvinfer1::Dims3(1, num, 256))) {
      return false;
    }
    float *keypoints = session.Input(names[i]);
    float *descriptors = session.Input(names[i + 2]);
    for (int j = 0; j < num; ++j) {
      const float *feature = features[i]->data() + static_cast<size_t>(j) * 259;
      std::memcpy(keypoints + j * 2, feature + 1, 2 * sizeof(float));
      std::memcpy(descriptors + j * 256, feature + 3, 256 * sizeof(float));
    }
  }
  if (!session.Run()) {
    return false;
  }
  filter_matches(session.Output(lightglue_config_.output_tensor_names[0]), features0.cols(), features1.cols(), matches_index, matches_score);
  return true;
}

void SuperPointLightGlue::save_engine() {
  if (lightglue_config_.engine_file.empty()) return;
  if (engine_ != nullptr) {
    nvinfer1::IHostMemory *data = engine_->serialize();
    std::ofstream file(lightglue_config_.engine_file, std::ios::binary);
    ;
    if (!file) return;
    file.write(reinterpret_cast<const char *>(data->data()), data->size());
  }
}

bool SuperPointLightGlue::deserialize_engine() {
  std::ifstream file(lightglue_config_.engine_file, std::ios::binary);
  if (file.is_open()) {
    file.seekg(0, std::ifstream::end);
    size_t size = file.tellg();
    file.seekg(0, std::ifstream::beg);
    char *model_stream = new char[size];
    file.read(model_stream, size);
    file.close();
    nvinfer1::IRuntime *runtime = nvinfer1::createInferRuntime(gLogger);
    if (runtime == nullptr) {
      delete[] model_stream;
      return false;
    }
    engine_ = std::shared_ptr<nvinfer1::ICudaEngine>(runtime->deserializeCudaEngine(model_stream, size));
    if (engine_ == nullptr) {
      delete[] model_stream;
      return false;
    }
    delete[] model_stream;
    return true;
  }
  return false;
}
