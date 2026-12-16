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

using namespace tensorrt_log;

namespace {
const char* kInputName = "input";
const char* kOutputNames[] = {"scores", "descriptors", "lines_adjusted", "scores_line"};
const char* kRawScoresName = "scores_raw";   // heat map before the non-maximum suppression (sub-pixel keypoints)
}  // namespace

PLNet::OutputBuffer::~OutputBuffer() {
  if (device) cudaFree(device);
}

#if NV_TENSORRT_MAJOR >= 10
void* PLNet::OutputBuffer::reallocateOutputAsync(char const*, void*, uint64_t size, uint64_t, cudaStream_t) noexcept {
#else
void* PLNet::OutputBuffer::reallocateOutput(char const*, void*, uint64_t size, uint64_t) noexcept {
#endif
  size = std::max<uint64_t>(size, 1);
  if (size > capacity) {
    if (device) cudaFree(device);
    device = nullptr;
    capacity = 0;
    if (cudaMalloc(&device, size) != cudaSuccess) return nullptr;
    capacity = size;
  }
  return device;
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

PLNet::~PLNet() {
  context_.reset();
  engine_.reset();
  runtime_.reset();
  if (input_device_) cudaFree(input_device_);
  if (stream_) cudaStreamDestroy(stream_);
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
  context_.reset(engine_->createExecutionContext());
  if (!context_) return false;
  if (cudaStreamCreate(&stream_) != cudaSuccess) return false;

  input_host_.resize(resized_width * resized_height);
  if (cudaMalloc(&input_device_, input_host_.size() * sizeof(float)) != cudaSuccess) return false;
  if (!context_->setInputShape(kInputName, nvinfer1::Dims4(1, 1, resized_height, resized_width))) return false;
  if (!context_->setTensorAddress(kInputName, input_device_)) return false;
  for (const char* name : kOutputNames) {
    auto& output = outputs_[name];
    output.reset(new OutputBuffer());
    if (!context_->setOutputAllocator(name, output.get())) {
      std::cout << "PLNet: the engine has no output " << name << std::endl;
      return false;
    }
  }
  if (HasOutput(kRawScoresName)) {
    auto& output = outputs_[kRawScoresName];
    output.reset(new OutputBuffer());
    if (!context_->setOutputAllocator(kRawScoresName, output.get())) return false;
  } else if (plnet_config_.subpixel) {
    std::cout << "PLNet: " << plnet_config_.plnet_onnx << " has no output " << kRawScoresName
              << " (scripts/merge_plnet_onnx.py), the keypoints stay at integer pixels" << std::endl;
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

bool PLNet::infer(const cv::Mat &image, Eigen::Matrix<float, 259, Eigen::Dynamic> &features,
    std::vector<Eigen::Vector4d>& lines, Eigen::Matrix<float, 259, Eigen::Dynamic>& junctions, bool junction_detection) {
  if (!context_) return false;
  StageTimes::Clock::time_point t = StageTimes::Clock::now();
  if (!process_image(image)) return false;
  if (cudaMemcpyAsync(input_device_, input_host_.data(), input_host_.size() * sizeof(float),
                      cudaMemcpyHostToDevice, stream_) != cudaSuccess) return false;
  t = GlobalStageTimes().Lap("plnet.input", t);

  if (!context_->enqueueV3(stream_)) return false;
  if (cudaStreamSynchronize(stream_) != cudaSuccess) return false;
  t = GlobalStageTimes().Lap("plnet.execute", t);

  for (auto& kv : outputs_) {
    if (kv.first == kRawScoresName && !plnet_config_.subpixel) continue;
    OutputBuffer& output = *kv.second;
    output.host.resize(output.Volume());
    if (output.host.empty()) continue;
    if (cudaMemcpyAsync(output.host.data(), output.device, output.host.size() * sizeof(float),
                        cudaMemcpyDeviceToHost, stream_) != cudaSuccess) return false;
  }
  if (cudaStreamSynchronize(stream_) != cudaSuccess) return false;
  GlobalStageTimes().Lap("plnet.output", t);

  return process_output(features, lines, junctions, junction_detection);
}

bool PLNet::process_image(const cv::Mat &image) {
  if (image.empty()) return false;

  input_width = image.cols;
  input_height = image.rows;

  w_scale = (float)input_width / resized_width;
  h_scale = (float)input_height / resized_height;

  float* host_data_buffer = input_host_.data();

  cv::Mat resized_image;
  cv::resize(image, resized_image, cv::Size(resized_width, resized_height));

  for (int row = 0; row < resized_height; ++row) {
    const uchar *ptr = resized_image.ptr(row);
    int row_shift = row * resized_width;
    for (int col = 0; col < resized_width; ++col) {
      host_data_buffer[row_shift + col] = float(ptr[0]) / 255.0;
      ptr++;
    }
  }

  return true;
}

void PLNet::detect_point(const float* heat_map, Eigen::Matrix<float, 259, Eigen::Dynamic>& features, 
    int h, int w, float threshold, int border, int top_k) {
  std::vector<float> scores_v;
  std::vector<float> kpt_xs, kpt_ys;

  scores_v.reserve(top_k);
  kpt_xs.reserve(top_k);
  kpt_ys.reserve(top_k);

  int heat_map_size = w * h;

  int min_x = border;
  int min_y = border;
  int max_x = w - border;
  int max_y = h - border;

  for(int i = 0; i < heat_map_size; ++i){
    float score = *(heat_map+i);
    if(score < threshold) continue;

    int y = int(i / w);
    int x = i - y * w;

    if(x < min_x || x > max_x || y < min_y || y > max_y) continue;

    scores_v.emplace_back(*(heat_map+i));
    kpt_xs.emplace_back(float(x));
    kpt_ys.emplace_back(float(y));
  }


  if(scores_v.size() > top_k){
    std::vector<size_t> indexes = sort_indexes(scores_v);
    features.resize(259, top_k);
    for(int i = 0; i < top_k; ++i){
      features(0, i) = scores_v[indexes[i]];
      features(1, i) = kpt_xs[indexes[i]];
      features(2, i) = kpt_ys[indexes[i]];
    }
  }else{
    features.resize(259, scores_v.size());
    features.row(0) = Eigen::Map<Eigen::Matrix<float, 1, Eigen::Dynamic>>(scores_v.data(), 1, scores_v.size());
    features.row(1) = Eigen::Map<Eigen::Matrix<float, 1, Eigen::Dynamic>>(kpt_xs.data(), 1, kpt_xs.size());
    features.row(2) = Eigen::Map<Eigen::Matrix<float, 1, Eigen::Dynamic>>(kpt_ys.data(), 1, kpt_ys.size());
  }

}

std::vector<size_t> PLNet::sort_indexes(std::vector<float> &data) {
  std::vector<size_t> indexes(data.size());
  iota(indexes.begin(), indexes.end(), 0);
  sort(indexes.begin(), indexes.end(), [&data](size_t i1, size_t i2) { return data[i1] > data[i2]; });
  return indexes;
}

int PLNet::clip(int val, int max) {
  if (val < 0) return 0;
  return std::min(val, max - 1);
}

void PLNet::extract_descriptors(const float *descriptors, Eigen::Matrix<float, 259, Eigen::Dynamic> &features, int h, int w, int s){
  float sx = 2.f / (w * s - s / 2 - 0.5);
  float bx = (1 - s) / (w * s - s / 2 - 0.5) - 1;

  float sy = 2.f / (h * s - s / 2 - 0.5);
  float by = (1 - s) / (h * s - s / 2 - 0.5) - 1;

  Eigen::Array<float, 1, Eigen::Dynamic> kpts_x_norm = features.block(1, 0, 1, features.cols()).array() * sx + bx;
  Eigen::Array<float, 1, Eigen::Dynamic> kpts_y_norm = features.block(2, 0, 1, features.cols()).array() * sy + by;

  kpts_x_norm = (kpts_x_norm + 1) * 0.5;
  kpts_y_norm = (kpts_y_norm + 1) * 0.5;

  for(int j = 0; j < features.cols(); ++j){
    float ix = kpts_x_norm(0, j) * (w - 1);
    float iy = kpts_y_norm(0, j) * (h - 1);

    int ix_nw = clip(std::floor(ix), w);
    int iy_nw = clip(std::floor(iy), h);

    int ix_ne = clip(ix_nw + 1, w);
    int iy_ne = clip(iy_nw, h);

    int ix_sw = clip(ix_nw, w);
    int iy_sw = clip(iy_nw + 1, h);

    int ix_se = clip(ix_nw + 1, w);
    int iy_se = clip(iy_nw + 1, h);

    float nw = (ix_se - ix) * (iy_se - iy);
    float ne = (ix - ix_sw) * (iy_sw - iy);
    float sw = (ix_ne - ix) * (iy - iy_ne);
    float se = (ix - ix_nw) * (iy - iy_nw);

    for (int i = 0; i < 256; ++i) {
      // 256x60x106 dhw
      // x * height * depth + y * depth + z
      float nw_val = descriptors[i * h * w + iy_nw * w + ix_nw];
      float ne_val = descriptors[i * h * w + iy_ne * w + ix_ne];
      float sw_val = descriptors[i * h * w + iy_sw * w + ix_sw];
      float se_val = descriptors[i * h * w + iy_se * w + ix_se];
      features(i+3, j) = nw_val * nw + ne_val * ne + sw_val * sw + se_val * se;
    }
  }

  Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic> descriptor_matrix = features.block(3, 0, features.rows() - 3, features.cols());
  descriptor_matrix.colwise().normalize();
  features.block(3, 0, features.rows() - 3, features.cols()) = descriptor_matrix;
}

bool PLNet::keypoints_decoder(const float* scores, const float* descriptors, Eigen::Matrix<float, 259, Eigen::Dynamic> &features){
  detect_point(scores, features, resized_height, resized_width, plnet_config_.keypoint_threshold, plnet_config_.remove_borders, plnet_config_.max_keypoints);
  if (plnet_config_.subpixel && outputs_.count(kRawScoresName)) {
    const std::vector<float>& raw = outputs_[kRawScoresName]->host;
    if (raw.size() == size_t(resized_width * resized_height)) {
      RefineKeypointsSubpixel(raw.data(), resized_height, resized_width, features);
    }
  }
  extract_descriptors(descriptors, features, resized_height / 8, resized_width / 8, 8);
  return true;
}

bool PLNet::junction_detector(const float* scores, const float* descriptors, 
    std::vector<std::vector<bool>>& junction_map, Eigen::Matrix<float, 259, Eigen::Dynamic> &junctions){
  int border = std::max(plnet_config_.remove_borders, 0);
  std::vector<float> js, jx, jy;
  for(int y = border; y < resized_height-border; y++){
    for(int x = border; x < resized_width-border; x++){
      if(junction_map[y][x]){
        js.push_back(*(scores+x+y*resized_width));
        jx.push_back(x);
        jy.push_back(y);
      }
    }
  }


  junctions.resize(259, js.size());
  junctions.row(0) = Eigen::Map<Eigen::Matrix<float, 1, Eigen::Dynamic>>(js.data(), 1, js.size());
  junctions.row(1) = Eigen::Map<Eigen::Matrix<float, 1, Eigen::Dynamic>>(jx.data(), 1, jx.size());
  junctions.row(2) = Eigen::Map<Eigen::Matrix<float, 1, Eigen::Dynamic>>(jy.data(), 1, jy.size());

  extract_descriptors(descriptors, junctions, resized_height / 8, resized_width / 8, 8);

  return true;
}

bool PLNet::process_output(Eigen::Matrix<float, 259, Eigen::Dynamic> &features,
    std::vector<Eigen::Vector4d>& lines, Eigen::Matrix<float, 259, Eigen::Dynamic>& junctions, bool junction_detection) {
  StageTimes::Clock::time_point t = StageTimes::Clock::now();
  float *scores = outputs_["scores"]->host.data();                                // 512x512
  const float *descriptors = outputs_["descriptors"]->host.data();                // 256x64x64
  const float *line_ajusted_hbuffer = outputs_["lines_adjusted"]->host.data();    // num_lines x 4
  const float *scores_line_hbuffer = outputs_["scores_line"]->host.data();        // num_lines
  const int num_lines = static_cast<int>(outputs_["scores_line"]->host.size());
  if (outputs_["scores"]->host.size() != size_t(resized_width * resized_height) ||
      outputs_["descriptors"]->host.size() != size_t(256 * (resized_width / 8) * (resized_height / 8)) ||
      outputs_["lines_adjusted"]->host.size() != size_t(4 * num_lines)) {
    std::cout << "PLNet: unexpected output sizes" << std::endl;
    return false;
  }

  std::vector<std::vector<bool>> junction_map(resized_height, std::vector<bool>(resized_width, false));
  const float length_square_threshold = plnet_config_.line_length_threshold * plnet_config_.line_length_threshold;
  for (int i = 0; i < num_lines; ++i) {
    if (scores_line_hbuffer[i] < 0.5) continue;

    float x1 = line_ajusted_hbuffer[i * 4] * 4;
    float y1 = line_ajusted_hbuffer[i * 4 + 1] * 4;
    float x2 = line_ajusted_hbuffer[i * 4 + 2] * 4;
    float y2 = line_ajusted_hbuffer[i * 4 + 3] * 4;

    int xi1 = (int)(x1+0.1); // x1, x2, y1, and y2 are converted from int in fact.
    int yi1 = (int)(y1+0.1);
    int xi2 = (int)(x2+0.1);
    int yi2 = (int)(y2+0.1);
    int border = std::max(plnet_config_.remove_borders, 0);
    bool p1_valid = (xi1 > border) && (xi1 < resized_width - border) && (yi1 > border) && (yi1 < resized_height - border);
    bool p2_valid = (xi2 > border) && (xi2 < resized_width - border) && (yi2 > border) && (yi2 < resized_height - border);
    junction_map[yi1][xi1] = p1_valid;
    junction_map[yi2][xi2] = p2_valid;

    if(scores_line_hbuffer[i] < plnet_config_.line_threshold) continue;

    float length_square = (x2-x1)*(x2-x1) + (y2-y1)*(y2-y1);
    if(length_square < length_square_threshold) continue;

    lines.emplace_back(x1, y1, x2, y2);

    // add some junctions to keypoints by add scores
    // if(scores_line_hbuffer[i] > 0.8 && junction_detection){
    //   if(p1_valid){
    //     int idx1 = xi1 + yi1 * resized_width;
    //     *(scores + idx1) += plnet_config_.keypoint_threshold;
    //   }

    //   if(p2_valid){
    //     int idx2 = xi2 + yi2 * resized_width;
    //     *(scores + idx2) += plnet_config_.keypoint_threshold;
    //   }
    // }
  }

  if(!keypoints_decoder(scores, descriptors, features)){
    return false;
  }


  if(junction_detection){
    if(!junction_detector(scores, descriptors, junction_map, junctions)){
      return false;
    }
    junctions.block(1, 0, 1, junctions.cols()) = junctions.block(1, 0, 1, junctions.cols()) * w_scale;
    junctions.block(2, 0, 1, junctions.cols()) = junctions.block(2, 0, 1, junctions.cols()) * h_scale;
  }

  // re-scale
  features.block(1, 0, 1, features.cols()) = features.block(1, 0, 1, features.cols()) * w_scale;
  features.block(2, 0, 1, features.cols()) = features.block(2, 0, 1, features.cols()) * h_scale;

  for(int i = 0; i < lines.size(); i++){
    lines[i][0] *= w_scale;
    lines[i][1] *= h_scale;
    lines[i][2] *= w_scale;
    lines[i][3] *= h_scale;
  }
  GlobalStageTimes().Lap("plnet.postprocess", t);

  return true;
}

#endif  // AIRSLAM_PLNET_SUPPORTED
