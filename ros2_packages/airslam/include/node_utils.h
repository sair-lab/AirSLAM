#ifndef NODE_UTILS_H_
#define NODE_UTILS_H_

#include <stdexcept>
#include <string>

#include <rclcpp/rclcpp.hpp>

#include "utils.h"

inline std::string GetStringParameter(rclcpp::Node& node, const std::string& name){
  return node.declare_parameter<std::string>(name, "");
}

// parameter with the path of an existing file
inline std::string GetFileParameter(rclcpp::Node& node, const std::string& name){
  const std::string path = GetStringParameter(node, name);
  if(!FileExists(path)){
    throw std::runtime_error("parameter " + name + ": file '" + path + "' doesn't exist");
  }
  return path;
}

#endif  // NODE_UTILS_H_
