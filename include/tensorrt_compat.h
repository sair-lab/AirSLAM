#ifndef TENSORRT_COMPAT_H_
#define TENSORRT_COMPAT_H_

#include <cstring>
#include <string>
#include <vector>

#include <NvInfer.h>
#include <cuda_runtime_api.h>

// PLNet (one engine with data-dependent output shapes) needs TensorRT >= 8.6. Define AIRSLAM_PLNET_SUPPORTED=0 at
// compile time to build without it.
#ifndef AIRSLAM_PLNET_SUPPORTED
#if NV_TENSORRT_MAJOR > 8 || (NV_TENSORRT_MAJOR == 8 && NV_TENSORRT_MINOR >= 6)
#define AIRSLAM_PLNET_SUPPORTED 1
#else
#define AIRSLAM_PLNET_SUPPORTED 0
#endif
#endif

namespace tensorrt_compat {

inline int GetNbBindings(const nvinfer1::ICudaEngine* engine) {
#if NV_TENSORRT_MAJOR >= 10
  return engine->getNbIOTensors();
#else
  return engine->getNbBindings();
#endif
}

inline const char* GetBindingName(const nvinfer1::ICudaEngine* engine, int index) {
#if NV_TENSORRT_MAJOR >= 10
  return engine->getIOTensorName(index);
#else
  return engine->getBindingName(index);
#endif
}

inline int GetBindingIndex(const nvinfer1::ICudaEngine* engine, const char* name) {
#if NV_TENSORRT_MAJOR >= 10
  const int nb_tensors = engine->getNbIOTensors();
  for (int i = 0; i < nb_tensors; ++i) {
    const char* tensor_name = engine->getIOTensorName(i);
    if (tensor_name != nullptr && std::strcmp(tensor_name, name) == 0) {
      return i;
    }
  }
  return -1;
#else
  return engine->getBindingIndex(name);
#endif
}

inline bool BindingIsInput(const nvinfer1::ICudaEngine* engine, int index) {
#if NV_TENSORRT_MAJOR >= 10
  return engine->getTensorIOMode(GetBindingName(engine, index)) == nvinfer1::TensorIOMode::kINPUT;
#else
  return engine->bindingIsInput(index);
#endif
}

inline nvinfer1::DataType GetBindingDataType(const nvinfer1::ICudaEngine* engine, int index) {
#if NV_TENSORRT_MAJOR >= 10
  return engine->getTensorDataType(GetBindingName(engine, index));
#else
  return engine->getBindingDataType(index);
#endif
}

inline int GetBindingVectorizedDim(const nvinfer1::ICudaEngine* engine, int index) {
#if NV_TENSORRT_MAJOR >= 10
  return engine->getTensorVectorizedDim(GetBindingName(engine, index));
#else
  return engine->getBindingVectorizedDim(index);
#endif
}

inline int GetBindingComponentsPerElement(const nvinfer1::ICudaEngine* engine, int index) {
#if NV_TENSORRT_MAJOR >= 10
  return engine->getTensorComponentsPerElement(GetBindingName(engine, index));
#else
  return engine->getBindingComponentsPerElement(index);
#endif
}

inline nvinfer1::Dims GetBindingDimensions(
    const nvinfer1::ICudaEngine* engine, const nvinfer1::IExecutionContext* context, int index) {
#if NV_TENSORRT_MAJOR >= 10
  return context ? context->getTensorShape(GetBindingName(engine, index))
                 : engine->getTensorShape(GetBindingName(engine, index));
#else
  return context ? context->getBindingDimensions(index) : engine->getBindingDimensions(index);
#endif
}

inline bool SetBindingDimensions(
    const nvinfer1::ICudaEngine* engine, nvinfer1::IExecutionContext* context, int index, const nvinfer1::Dims& dims) {
#if NV_TENSORRT_MAJOR >= 10
  return context->setInputShape(GetBindingName(engine, index), dims);
#else
  return context->setBindingDimensions(index, dims);
#endif
}

inline void SetTensorAddresses(
    const nvinfer1::ICudaEngine* engine, nvinfer1::IExecutionContext* context, const std::vector<void*>& bindings) {
#if NV_TENSORRT_MAJOR >= 10
  const int nb_tensors = GetNbBindings(engine);
  for (int i = 0; i < nb_tensors; ++i) {
    context->setTensorAddress(GetBindingName(engine, i), bindings[i]);
  }
#else
  (void) engine;
  (void) context;
  (void) bindings;
#endif
}

// asynchronous, on the given stream
inline bool Execute(nvinfer1::IExecutionContext* context,
    const nvinfer1::ICudaEngine* engine, const std::vector<void*>& bindings, cudaStream_t stream = 0) {
#if NV_TENSORRT_MAJOR >= 10
  SetTensorAddresses(engine, context, bindings);
  return context->enqueueV3(stream);
#else
  (void) engine;
  return context->enqueueV2(const_cast<void* const*>(bindings.data()), stream, nullptr);
#endif
}

}  // namespace tensorrt_compat

#endif  // TENSORRT_COMPAT_H_
