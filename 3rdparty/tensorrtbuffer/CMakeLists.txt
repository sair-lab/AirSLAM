cmake_minimum_required(VERSION 3.6)
project(tensorrtbuffer)

set(CMAKE_CXX_STANDARD 17)

if(POLICY CMP0146)
    cmake_policy(SET CMP0146 OLD)
endif()

find_package(CUDA REQUIRED)
include_directories("${CUDA_INCLUDE_DIRS}")

include_directories(
    ${PROJECT_SOURCE_DIR}/include
)

set(LIBRARY_OUTPUT_PATH ${PROJECT_SOURCE_DIR}/lib)

# AirSLAM only relies on BufferManager/common utilities plus the shared logger.
# The heavier NVIDIA sample helper sources pull in deprecated TRT10-removed APIs
# (legacy parsers, fully-connected layer helpers, etc.), so we keep this target
# limited to the pieces the project actually uses.
add_library(tensorrtbuffer SHARED src/logger.cpp)


