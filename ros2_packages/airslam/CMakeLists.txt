cmake_minimum_required(VERSION 3.12)
project(air_slam_ros2)

# catkin finds this package too: nothing to build with ROS 1, see ros1_packages/airslam
if("$ENV{ROS_VERSION}" STREQUAL "1")
  return()
endif()

get_filename_component(AIR_SLAM_PACKAGE_DIR "${CMAKE_CURRENT_SOURCE_DIR}" REALPATH)
get_filename_component(AIR_SLAM_ROOT_DIR "${AIR_SLAM_PACKAGE_DIR}/../.." REALPATH)
set(AIR_SLAM_CORE_DIR "${AIR_SLAM_ROOT_DIR}/core")

find_package(ament_cmake REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(visualization_msgs REQUIRED)

include(${AIR_SLAM_CORE_DIR}/cmake/air_slam_core.cmake)

add_library(air_slam_ros2_publisher SHARED src/ros2_publisher.cpp)
target_include_directories(air_slam_ros2_publisher PUBLIC ${AIR_SLAM_PACKAGE_DIR}/include)
target_link_libraries(air_slam_ros2_publisher air_slam_core)
ament_target_dependencies(air_slam_ros2_publisher
  cv_bridge geometry_msgs nav_msgs rclcpp sensor_msgs std_msgs tf2_ros visualization_msgs)

foreach(node visual_odometry map_refinement relocalization)
  add_executable(${node}_node src/${node}_node.cpp)
  target_link_libraries(${node}_node air_slam_ros2_publisher)
endforeach()

install(TARGETS air_slam_core air_slam_ros2_publisher tensorrtbuffer
  LIBRARY DESTINATION lib)
install(TARGETS visual_odometry_node map_refinement_node relocalization_node test_feature
  RUNTIME DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch rviz DESTINATION share/${PROJECT_NAME} PATTERN "__pycache__" EXCLUDE)

# The launch files use configs/, output/ and voc/ of the source tree: the TensorRT engines are built and cached in output/
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/source_dir "${AIR_SLAM_ROOT_DIR}")
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/source_dir DESTINATION share/${PROJECT_NAME})

ament_package()
