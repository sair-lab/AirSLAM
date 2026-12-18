//
// Created by haoyuefan on 2021/9/22.
//
#include "plnet.h"

#if AIRSLAM_PLNET_SUPPORTED

#include <NvInferPlugin.h>
#include <NvOnnxParser.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <utility>

#include "3rdparty/tensorrtbuffer/include/logger.h"
#include "stage_times.h"
#include "subpixel.h"
#include "feature_decoding.h"

using namespace tensorrt_log;

namespace {
const char* kInputName = "input";
const char* kOutputNames[] = {"scores", "descriptors", "lines_adjusted", "scores_line"};
const char* kRawScoresName = "scores_raw";   // heat map before the non-maximum suppression (sub-pixel keypoints)
}  // namespace

#if NV_TENSORRT_MAJOR >= 10
void* PLNet::OutputBuffer::reallocateOutputAsync(char const*, void*, uint64_t size, uint64_t, cudaStream_t) noexcept {
#else
void* PLNet::OutputBuffer::reallocateOutput(char const*, void*, uint64_t size, uint64_t) noexcept {
#endif
  return buffer.Resize(std::max<uint64_t>((size + sizeof(float) - 1) / sizeof(float), 1)) ? buffer.device() : nullptr;
}

void PLNet::OutputBuffer::notifyShape(char const*, nvinfer1::Dims const& d) noexcept {
  dims = d;
}

size_t PLNet::OutputBuffer::Volume() const {
  size_t volume = 1;
  for (int i = 0; i < dims.nbDims; ++i) volume *= std::max<int64_t>(dims.d[i], 0);
  return volume;
}

PLNet::PLNet(PLNetConfig& plnet_config) : plnet_config_(plnet_config), resized_width(512), resized_height(512){
  setReportableSeverity(Logger::Severity::kINTERNAL_ERROR);
}

PLNet::Session::~Session() {
  context.reset();
  if (stream) cudaStreamDestroy(stream);
}

PLNet::~PLNet() {
  for (Session& session : sessions_) session.context.reset();
  engine_.reset();
  runtime_.reset();
}

bool PLNet::build() {
  // the model's ScatterElements with reduction (first line candidate of each junction pair) is a TensorRT plugin
  if (!initLibNvInferPlugins(&gLogger.getTRTLogger(), "")) return false;
  runtime_.reset(nvinfer1::createInferRuntime(gLogger.getTRTLogger()));
  if (!runtime_) return false;
  if (!load_engine() && !build_engine()) {
    std::cout << "PLNet: cannot build the engine from " << plnet_config_.plnet_onnx << std::endl;
    return false;
  }
  for (Session& session : sessions_) {
    if (!init_session(session)) return false;
  }
  if (plnet_config_.subpixel && !HasOutput(kRawScoresName)) {
    std::cout << "PLNet: " << plnet_config_.plnet_onnx << " has no output " << kRawScoresName
              << " (scripts/merge_plnet_onnx.py), the keypoints stay at integer pixels" << std::endl;
  }
  return true;
}

bool PLNet::init_session(Session& session) {
  session.context.reset(engine_->createExecutionContext());
  if (!session.context) return false;
  if (cudaStreamCreate(&session.stream) != cudaSuccess) return false;

  if (!session.input.Resize(resized_width * resized_height)) return false;
  if (!session.context->setInputShape(kInputName, nvinfer1::Dims4(1, 1, resized_height, resized_width))) return false;
  if (!session.context->setTensorAddress(kInputName, session.input.device())) return false;
  std::vector<std::string> names(std::begin(kOutputNames), std::end(kOutputNames));
  if (HasOutput(kRawScoresName)) names.push_back(kRawScoresName);
  for (const std::string& name : names) {
    auto& output = session.outputs[name];
    output.reset(new OutputBuffer());
    if (!session.context->setOutputAllocator(name.c_str(), output.get())) {
      std::cout << "PLNet: the engine has no output " << name << std::endl;
      return false;
    }
  }
  return true;
}

bool PLNet::HasOutput(const char* name) const {
  for (int i = 0; i < engine_->getNbIOTensors(); ++i) {
    if (std::strcmp(engine_->getIOTensorName(i), name) == 0) return true;
  }
  return false;
}

bool PLNet::build_engine() {
  std::unique_ptr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(gLogger.getTRTLogger()));
  if (!builder) return false;
#if NV_TENSORRT_MAJOR >= 10
  const uint32_t network_flags = 0;  // explicit batch is the only mode
#else
  const uint32_t network_flags = 1U << static_cast<uint32_t>(nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
#endif
  std::unique_ptr<nvinfer1::INetworkDefinition> network(builder->createNetworkV2(network_flags));
  std::unique_ptr<nvinfer1::IBuilderConfig> config(builder->createBuilderConfig());
  std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network, gLogger.getTRTLogger()));
  if (!network || !config || !parser) return false;
  if (!parser->parseFromFile(plnet_config_.plnet_onnx.c_str(), static_cast<int>(nvinfer1::ILogger::Severity::kERROR))) {
    for (int i = 0; i < parser->getNbErrors(); ++i) std::cout << "PLNet: " << parser->getError(i)->desc() << std::endl;
    return false;
  }

  bool merged = false;
  for (int i = 0; i < network->getNbOutputs(); ++i) merged |= std::string(network->getOutput(i)->getName()) == "lines_adjusted";
  if (!merged) {
    std::cout << "PLNet: " << plnet_config_.plnet_onnx << " is not a merged model (scripts/merge_plnet_onnx.py)" << std::endl;
    return false;
  }
  // FP32 with TF32 matrix math, as the former stage-0 engine. FP16 is not used: the builder then computes parts of
  // stage 0 in FP16 (layer precision constraints do not hold for all layers), which changes the detected lines.
  config->setFlag(nvinfer1::BuilderFlag::kTF32);

  // one input size: with a range of sizes the TensorRT 10.8 builder fails on the stage-1 reshapes whose size depends
  // on the number of lines
  const nvinfer1::Dims4 input_dims(1, 1, resized_height, resized_width);
  nvinfer1::IOptimizationProfile* profile = builder->createOptimizationProfile();
  profile->setDimensions(kInputName, nvinfer1::OptProfileSelector::kMIN, input_dims);
  profile->setDimensions(kInputName, nvinfer1::OptProfileSelector::kOPT, input_dims);
  profile->setDimensions(kInputName, nvinfer1::OptProfileSelector::kMAX, input_dims);
  config->addOptimizationProfile(profile);

  std::cout << "PLNet: building the TensorRT engine (once, takes several minutes)" << std::endl;
  std::unique_ptr<nvinfer1::IHostMemory> plan(builder->buildSerializedNetwork(*network, *config));
  if (!plan) return false;
  engine_.reset(runtime_->deserializeCudaEngine(plan->data(), plan->size()));
  if (!engine_) return false;
  std::ofstream file(plnet_config_.plnet_engine, std::ios::binary);
  if (file) file.write(reinterpret_cast<const char*>(plan->data()), plan->size());
  return true;
}

bool PLNet::load_engine() {
  // a missing, truncated or incompatible engine file returns false, so that build() rebuilds it from the ONNX model
  std::ifstream file(plnet_config_.plnet_engine, std::ios::binary | std::ios::ate);
  if (!file.is_open()) return false;
  size_t size = file.tellg();
  file.seekg(0, std::ios::beg);
  std::vector<char> plan(size);
  file.read(plan.data(), size);
  if (size == 0 || !file) return false;
  engine_.reset(runtime_->deserializeCudaEngine(plan.data(), size));
  if (!engine_) return false;
  for (const char* name : kOutputNames) {
    if (!HasOutput(name)) {
      engine_.reset();
      return false;
    }
  }
  // an engine from a model without scores_raw: rebuild it when sub-pixel keypoints are wanted, the model may have it
  if (plnet_config_.subpixel && !HasOutput(kRawScoresName)) {
    std::cout << "PLNet: " << plnet_config_.plnet_engine << " has no output " << kRawScoresName << ", rebuilding it"
              << std::endl;
    engine_.reset();
    return false;
  }
  // the engine is built for one input size
  nvinfer1::Dims dims = engine_->getProfileShape(kInputName, 0, nvinfer1::OptProfileSelector::kMAX);
  if (dims.nbDims != 4 || dims.d[2] != resized_height || dims.d[3] != resized_width) {
    engine_.reset();
    return false;
  }
  return true;
}

bool PLNet::infer(const cv::Mat &image, Eigen::Matrix<float, 259, Eigen::Dynamic> *features,
    std::vector<Eigen::Vector4d>& lines, Eigen::Matrix<float, 259, Eigen::Dynamic> *junctions, int session_id) {
  Session& session = sessions_[session_id];
  if (!session.context || image.empty()) return false;
  StageTimes::Clock::time_point t = StageTimes::Clock::now();
  cv::Mat resized_image;
  cv::resize(image, resized_image, cv::Size(resized_width, resized_height));
  ImageToFloat(resized_image, session.input.host());
  if (!session.input.Upload(session.stream)) return false;
  t = GlobalStageTimes().Lap("plnet.input", t);

  if (!session.context->enqueueV3(session.stream)) return false;
  if (cudaStreamSynchronize(session.stream) != cudaSuccess) return false;
  t = GlobalStageTimes().Lap("plnet.execute", t);

  const bool subpixel = features && plnet_config_.subpixel && session.outputs.count(kRawScoresName);
  for (auto& kv : session.outputs) {
    if (kv.first == kRawScoresName && !subpixel) continue;
    if ((kv.first == "scores" || kv.first == "descriptors") && !features && !junctions) continue;
    OutputBuffer& output = *kv.second;
    if (!output.buffer.Resize(output.Volume()) || !output.buffer.Download(session.stream)) return false;
  }
  if (cudaStreamSynchronize(session.stream) != cudaSuccess) return false;
  t = GlobalStageTimes().Lap("plnet.output", t);

  const size_t num_lines = session.outputs["scores_line"]->buffer.size();
  if (session.outputs["lines_adjusted"]->buffer.size() != 4 * num_lines ||
      session.outputs["scores"]->Volume() != size_t(resized_width * resized_height) ||
      session.outputs["descriptors"]->Volume() != size_t(256 * (resized_width / 8) * (resized_height / 8))) {
    std::cout << "PLNet: unexpected output sizes" << std::endl;
    return false;
  }

  const float w_scale = (float)image.cols / resized_width;
  const float h_scale = (float)image.rows / resized_height;
  const float* scores = session.outputs["scores"]->buffer.host();              // 512x512
  const float* descriptors = session.outputs["descriptors"]->buffer.host();    // 256x64x64

  std::vector<std::vector<bool>> junction_map;
  if (junctions) junction_map.assign(resized_height, std::vector<bool>(resized_width, false));
  extract_lines(session, lines, junctions ? &junction_map : nullptr);
  for (Eigen::Vector4d& line : lines) {
    line[0] *= w_scale;
    line[1] *= h_scale;
    line[2] *= w_scale;
    line[3] *= h_scale;
  }

  if (features) {
    DetectKeypoints(scores, *features, resized_height, resized_width, plnet_config_.keypoint_threshold,
        plnet_config_.remove_borders, plnet_config_.max_keypoints);
    if (subpixel) RefineKeypointsSubpixel(session.outputs[kRawScoresName]->buffer.host(), resized_height, resized_width, *features);
    SampleDescriptors(descriptors, *features, resized_height / 8, resized_width / 8, 8);
    features->row(1) *= w_scale;
    features->row(2) *= h_scale;
  }

  if (junctions) {
    junction_detector(scores, descriptors, junction_map, *junctions);
    junctions->row(1) *= w_scale;
    junctions->row(2) *= h_scale;
  }
  GlobalStageTimes().Lap("plnet.postprocess", t);
  return true;
}

// lines in pixels of the network input; junction_map: end points of the line candidates
void PLNet::extract_lines(Session& session, std::vector<Eigen::Vector4d>& lines, std::vector<std::vector<bool>>* junction_map) {
  const float* line_data = session.outputs["lines_adjusted"]->buffer.host();     // num_lines x 4
  const float* line_scores = session.outputs["scores_line"]->buffer.host();      // num_lines
  const int num_lines = session.outputs["scores_line"]->buffer.size();
  const int border = std::max(plnet_config_.remove_borders, 0);
  const float length_square_threshold = plnet_config_.line_length_threshold * plnet_config_.line_length_threshold;
  for (int i = 0; i < num_lines; ++i) {
    if (line_scores[i] < 0.5) continue;

    float x1 = line_data[i * 4] * 4;
    float y1 = line_data[i * 4 + 1] * 4;
    float x2 = line_data[i * 4 + 2] * 4;
    float y2 = line_data[i * 4 + 3] * 4;

    if (junction_map) {
      int xi1 = (int)(x1+0.1); // x1, x2, y1, and y2 are converted from int in fact.
      int yi1 = (int)(y1+0.1);
      int xi2 = (int)(x2+0.1);
      int yi2 = (int)(y2+0.1);
      (*junction_map)[yi1][xi1] = (xi1 > border) && (xi1 < resized_width - border) && (yi1 > border) && (yi1 < resized_height - border);
      (*junction_map)[yi2][xi2] = (xi2 > border) && (xi2 < resized_width - border) && (yi2 > border) && (yi2 < resized_height - border);
    }

    if (line_scores[i] < plnet_config_.line_threshold) continue;

    float length_square = (x2-x1)*(x2-x1) + (y2-y1)*(y2-y1);
    if (length_square < length_square_threshold) continue;

    lines.emplace_back(x1, y1, x2, y2);
  }
}

void PLNet::junction_detector(const float* scores, const float* descriptors, 
    const std::vector<std::vector<bool>>& junction_map, Eigen::Matrix<float, 259, Eigen::Dynamic> &junctions){
  const int border = std::max(plnet_config_.remove_borders, 0);
  std::vector<Eigen::Vector3f> points;   // score, x, y
  for (int y = border; y < resized_height - border; y++) {
    for (int x = border; x < resized_width - border; x++) {
      if (junction_map[y][x]) points.emplace_back(scores[x + y * resized_width], x, y);
    }
  }

  junctions.resize(259, points.size());
  for (size_t i = 0; i < points.size(); ++i) junctions.block<3, 1>(0, i) = points[i];
  SampleDescriptors(descriptors, junctions, resized_height / 8, resized_width / 8, 8);
}

#endif  // AIRSLAM_PLNET_SUPPORTED
