#ifndef TENSORRT_SESSION_H_
#define TENSORRT_SESSION_H_

#include <algorithm>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include "tensorrt_compat.h"

// Memory of one tensor, on the device and page-locked on the host. It only grows.
class TensorBuffer {
 public:
  TensorBuffer() {}
  ~TensorBuffer() { Free(); }
  TensorBuffer(const TensorBuffer&) = delete;
  TensorBuffer& operator=(const TensorBuffer&) = delete;

  // number of floats
  bool Resize(size_t size) {
    size_ = size;
    if (size <= capacity_) return true;
    Free();
    size_ = size;
    if (cudaMalloc(&device_, size * sizeof(float)) != cudaSuccess) return false;
    if (cudaMallocHost(&host_, size * sizeof(float)) != cudaSuccess) return false;
    capacity_ = size;
    return true;
  }

  bool Upload(cudaStream_t stream) {
    return size_ == 0 || cudaMemcpyAsync(device_, host_, size_ * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess;
  }

  bool Download(cudaStream_t stream) {
    return size_ == 0 || cudaMemcpyAsync(host_, device_, size_ * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess;
  }

  float* host() { return static_cast<float*>(host_); }
  void* device() { return device_; }
  size_t size() const { return size_; }

 private:
  void Free() {
    if (device_) cudaFree(device_);
    if (host_) cudaFreeHost(host_);
    device_ = host_ = nullptr;
    size_ = capacity_ = 0;
  }

  void* device_ = nullptr;
  void* host_ = nullptr;
  size_t size_ = 0;
  size_t capacity_ = 0;
};

// Execution context of an engine with float inputs and outputs, with its own CUDA stream and buffers that are kept
// between the calls. Sessions of the same engine share the weights and can run at the same time in different threads;
// one session must not be used by two threads at once.
// Usage: SetInputShape() and fill Input() for every input, Run(), read Output().
class TensorRTSession {
 public:
  explicit TensorRTSession(std::shared_ptr<nvinfer1::ICudaEngine> engine) : engine_(engine) {}

  ~TensorRTSession() {
    context_.reset();
    if (stream_) cudaStreamDestroy(stream_);
  }

  bool Init() {
    if (!engine_) return false;
    context_.reset(engine_->createExecutionContext());
    if (!context_ || cudaStreamCreate(&stream_) != cudaSuccess) return false;
    const int num = tensorrt_compat::GetNbBindings(engine_.get());
    for (int i = 0; i < num; ++i) {
      if (tensorrt_compat::GetBindingDataType(engine_.get(), i) != nvinfer1::DataType::kFLOAT) {
        std::cout << "TensorRTSession: tensor " << tensorrt_compat::GetBindingName(engine_.get(), i) << " is not float" << std::endl;
        return false;
      }
      buffers_.emplace_back(new TensorBuffer());
    }
    addresses_.resize(num, nullptr);
    return true;
  }

  // allocates the input; the output shapes follow from the input shapes
  bool SetInputShape(const std::string& name, const nvinfer1::Dims& dims) {
    const int index = Index(name);
    return index >= 0 && tensorrt_compat::SetBindingDimensions(engine_.get(), context_.get(), index, dims) &&
        buffers_[index]->Resize(Volume(dims));
  }

  float* Input(const std::string& name) { return buffers_[Index(name)]->host(); }

  // skipped_output: an output that is not copied to the host
  bool Run(const std::string& skipped_output = "") {
    const int num = static_cast<int>(buffers_.size());
    for (int i = 0; i < num; ++i) {
      if (tensorrt_compat::BindingIsInput(engine_.get(), i)) {
        if (!buffers_[i]->Upload(stream_)) return false;
      } else if (!buffers_[i]->Resize(Volume(tensorrt_compat::GetBindingDimensions(engine_.get(), context_.get(), i)))) {
        return false;
      }
      addresses_[i] = buffers_[i]->device();
    }
    if (!tensorrt_compat::Execute(context_.get(), engine_.get(), addresses_, stream_)) return false;
    const int skipped = skipped_output.empty() ? -1 : Index(skipped_output);
    for (int i = 0; i < num; ++i) {
      if (i == skipped || tensorrt_compat::BindingIsInput(engine_.get(), i)) continue;
      if (!buffers_[i]->Download(stream_)) return false;
    }
    return cudaStreamSynchronize(stream_) == cudaSuccess;
  }

  const float* Output(const std::string& name) { return buffers_[Index(name)]->host(); }

 private:
  int Index(const std::string& name) const { return tensorrt_compat::GetBindingIndex(engine_.get(), name.c_str()); }

  static size_t Volume(const nvinfer1::Dims& dims) {
    size_t volume = 1;
    for (int i = 0; i < dims.nbDims; ++i) volume *= std::max<int64_t>(dims.d[i], 0);
    return volume;
  }

  std::shared_ptr<nvinfer1::ICudaEngine> engine_;
  std::unique_ptr<nvinfer1::IExecutionContext> context_;
  cudaStream_t stream_ = nullptr;
  std::vector<std::unique_ptr<TensorBuffer>> buffers_;
  std::vector<void*> addresses_;
};

#endif  // TENSORRT_SESSION_H_
