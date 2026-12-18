# air_slam_core: the SLAM system without ROS, included by the ROS 1 and ROS 2 packages.
# Set AIR_SLAM_CORE_DIR (this repository's core/) before including it.

set(CMAKE_CXX_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
if(POLICY CMP0146)
  cmake_policy(SET CMP0146 OLD)   # FindCUDA
endif()
list(APPEND CMAKE_MODULE_PATH ${AIR_SLAM_CORE_DIR}/cmake)

find_package(OpenCV 4.2 REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(CUDA REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(Boost REQUIRED COMPONENTS serialization)
find_package(G2O REQUIRED)
list(FILTER G2O_LIBRARIES EXCLUDE REGEX "NOTFOUND")   # optional g2o libraries that are not installed
find_package(Gflags REQUIRED)
find_package(Glog REQUIRED)

add_subdirectory(${AIR_SLAM_CORE_DIR}/3rdparty/tensorrtbuffer ${CMAKE_CURRENT_BINARY_DIR}/tensorrtbuffer)
add_subdirectory(${AIR_SLAM_CORE_DIR}/3rdparty/DBoW2 ${CMAKE_CURRENT_BINARY_DIR}/DBoW2)

set(AIR_SLAM_CORE_INCLUDE_DIRS
  ${AIR_SLAM_CORE_DIR}
  ${AIR_SLAM_CORE_DIR}/include
  ${OpenCV_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIRS}
  ${CUDA_INCLUDE_DIRS}
  ${YAML_CPP_INCLUDE_DIR}
  ${Boost_INCLUDE_DIRS}
  ${G2O_INCLUDE_DIR}
  ${GFLAGS_INCLUDE_DIRS}
  ${GLOG_INCLUDE_DIRS}
)

set(AIR_SLAM_CORE_SOURCES
  g2o_optimization/vertex_line3d.cc
  g2o_optimization/vertex_vi_pose.cc
  g2o_optimization/vertex_imu.cc
  g2o_optimization/edge_project_point.cc
  g2o_optimization/edge_project_line.cc
  g2o_optimization/edge_imu.cc
  g2o_optimization/edge_relative_pose.cc
  g2o_optimization/state_prior.cc
  g2o_optimization/loop_geometry.cc
  g2o_optimization/g2o_optimization.cc
  bow/FSuperpoint.cc
  bow/database.cc
  super_point.cpp
  feature_detector.cc
  super_glue.cpp
  light_glue.cpp
  plnet.cpp
  utils.cc
  camera.cc
  imu.cc
  dataset.cc
  frame.cc
  point_matcher.cc
  mappoint.cc
  mapline.cc
  line_processor.cc
  map.cc
  map_builder.cc
  map_refiner.cc
  map_user.cc
  timer.cc
  debug.cc
  apps.cc
)
list(TRANSFORM AIR_SLAM_CORE_SOURCES PREPEND ${AIR_SLAM_CORE_DIR}/src/)

add_library(air_slam_core SHARED ${AIR_SLAM_CORE_SOURCES})
target_compile_options(air_slam_core PRIVATE -w PUBLIC -Wno-deprecated-declarations)
target_include_directories(air_slam_core PUBLIC ${AIR_SLAM_CORE_INCLUDE_DIRS})
target_link_libraries(air_slam_core
  nvinfer
  nvonnxparser
  nvinfer_plugin
  ${OpenCV_LIBRARIES}
  ${CUDA_LIBRARIES}
  ${Boost_LIBRARIES}
  ${G2O_LIBRARIES}
  ${GFLAGS_LIBRARIES}
  ${GLOG_LIBRARIES}
  yaml-cpp
  tensorrtbuffer
  DBoW2
)

# Feature detection test: test_feature <camera yaml> <image folder> <model folder> <output folder>
add_executable(test_feature ${AIR_SLAM_CORE_DIR}/test/test_feature.cc)
target_link_libraries(test_feature air_slam_core)
