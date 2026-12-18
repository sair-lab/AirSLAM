#ifndef LOOP_GEOMETRY_H_
#define LOOP_GEOMETRY_H_

#include <map>
#include <vector>
#include <Eigen/Core>
#include <Eigen/Geometry>

#include "camera.h"
#include "frame.h"
#include "mappoint.h"
#include "utils.h"

typedef Eigen::Matrix<double, 6, 6> Matrix6d;

// Relative pose T12 (frame 2 in frame 1) with the covariance of the error [rotation, translation] of EdgeRelativePose:
// Log(R12_measured * R12^T), t12 - t12_measured.
struct RelativePose{
  Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
  Eigen::Vector3d t = Eigen::Vector3d::Zero();
  Matrix6d covariance = Matrix6d::Zero();
};

RelativePose RelativePoseOf(const Eigen::Matrix4d& Tw1, const Eigen::Matrix4d& Tw2);
RelativePose Inverse(const RelativePose& a);
RelativePose Compose(const RelativePose& a, const RelativePose& b);   // T13 = T12 * T23, independent errors

// covariance of the drift of the odometry over a motion of length `distance` (m) and rotation `angle` (rad)
Matrix6d OdometryDriftCovariance(double distance, double angle, bool use_imu);

// Covariance of the pose of `frame` in frame `Twr`, from the reprojection of map points in `frame` at pose Twf.
// mappoints[i] belongs to keypoint i (nullptr: not used). The uncertainty of each map point follows from its other
// observations, so that distant points with little parallax constrain the rotation but hardly the translation.
// Returns false if the pose is not determined.
bool ReprojectionCovariance(FramePtr frame, const Eigen::Matrix4d& Twf, const Eigen::Matrix4d& Twr, CameraPtr camera,
    const std::vector<MappointPtr>& mappoints, std::map<int, FramePtr>& keyframes, Matrix6d& covariance);

#endif  // LOOP_GEOMETRY_H_
