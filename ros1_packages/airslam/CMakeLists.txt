cmake_minimum_required(VERSION 3.12)
project(air_slam)

# colcon finds this package too: nothing to build with ROS 2, see ros2_packages/airslam
if("$ENV{ROS_VERSION}" STREQUAL "2")
  find_package(ament_cmake REQUIRED)
  ament_package()
  return()
endif()

get_filename_component(AIR_SLAM_PACKAGE_DIR "${CMAKE_CURRENT_SOURCE_DIR}" REALPATH)
get_filename_component(AIR_SLAM_CORE_DIR "${AIR_SLAM_PACKAGE_DIR}/../../core" REALPATH)

find_package(catkin REQUIRED COMPONENTS
  cv_bridge
  geometry_msgs
  nav_msgs
  roscpp
  sensor_msgs
  std_msgs
  tf
  visualization_msgs
)
catkin_package()

include(${AIR_SLAM_CORE_DIR}/cmake/air_slam_core.cmake)

add_library(air_slam_ros1_publisher SHARED src/ros_publisher.cc)
target_include_directories(air_slam_ros1_publisher PUBLIC ${AIR_SLAM_PACKAGE_DIR}/include ${catkin_INCLUDE_DIRS})
target_link_libraries(air_slam_ros1_publisher air_slam_core ${catkin_LIBRARIES})

foreach(node visual_odometry map_refinement relocalization)
  add_executable(${node} src/${node}_node.cpp)
  target_link_libraries(${node} air_slam_ros1_publisher)
endforeach()
