#include "g2o_optimization/loop_geometry.h"

#include <algorithm>
#include <cmath>

#include "imu.h"

RelativePose RelativePoseOf(const Eigen::Matrix4d& Tw1, const Eigen::Matrix4d& Tw2){
  RelativePose r;
  r.R = Tw1.block<3, 3>(0, 0).transpose() * Tw2.block<3, 3>(0, 0);
  r.t = Tw1.block<3, 3>(0, 0).transpose() * (Tw2.block<3, 1>(0, 3) - Tw1.block<3, 1>(0, 3));
  return r;
}

// With R = Exp(-w) * R_measured and t = t_measured + v, the error [w, v] is the one of EdgeRelativePose.
RelativePose Inverse(const RelativePose& a){
  RelativePose r;
  r.R = a.R.transpose();
  r.t = -(r.R * a.t);
  Matrix6d J = Matrix6d::Zero();
  J.block<3, 3>(0, 0) = -r.R;
  J.block<3, 3>(3, 0) = r.R * Hat(a.t);
  J.block<3, 3>(3, 3) = -r.R;
  r.covariance = J * a.covariance * J.transpose();
  return r;
}

RelativePose Compose(const RelativePose& a, const RelativePose& b){
  RelativePose r;
  r.R = a.R * b.R;
  r.t = a.R * b.t + a.t;
  Matrix6d Ja = Matrix6d::Identity(), Jb = Matrix6d::Zero();
  Ja.block<3, 3>(3, 0) = Hat(Eigen::Vector3d(a.R * b.t));
  Jb.block<3, 3>(0, 0) = a.R;
  Jb.block<3, 3>(3, 3) = a.R;
  r.covariance = Ja * a.covariance * Ja.transpose() + Jb * b.covariance * Jb.transpose();
  return r;
}

Matrix6d OdometryDriftCovariance(double distance, double angle, bool use_imu){
  // random walk and a part proportional to the motion (scale, calibration)
  const double kDegree = M_PI / 180.0;
  const double rotation = std::sqrt(std::pow(0.02 * kDegree, 2) + std::pow((use_imu ? 0.02 : 0.05) * kDegree, 2) * distance + std::pow(0.005 * angle, 2));
  const double translation = std::sqrt(std::pow(0.005, 2) + std::pow(0.02, 2) * distance + std::pow(0.01 * distance, 2));
  Matrix6d covariance = Matrix6d::Zero();
  covariance.diagonal().head<3>().setConstant(rotation * rotation);
  covariance.diagonal().tail<3>().setConstant(translation * translation);
  return covariance;
}

namespace{

const double kParallaxError = 0.5;   // pixel

// rows: u, v and, for stereo keypoints, u_right
Eigen::Matrix<double, 3, 3> ProjectionJacobian(const Eigen::Vector3d& pc, double fx, double fy, double bf, bool stereo){
  const double z_inv = 1.0 / pc(2), z_inv2 = z_inv * z_inv;
  Eigen::Matrix3d J = Eigen::Matrix3d::Zero();
  J << fx * z_inv, 0, -fx * pc(0) * z_inv2,
       0, fy * z_inv, -fy * pc(1) * z_inv2,
       0, 0, 0;
  if(stereo) J.row(2) << fx * z_inv, 0, (bf - fx * pc(0)) * z_inv2;
  return J;
}

}  // namespace

bool ReprojectionCovariance(FramePtr frame, const Eigen::Matrix4d& Twf, const Eigen::Matrix4d& Twr, CameraPtr camera,
    const std::vector<MappointPtr>& mappoints, std::map<int, FramePtr>& keyframes, Matrix6d& covariance){
  const double fx = camera->Fx(), fy = camera->Fy(), cx = camera->Cx(), cy = camera->Cy(), bf = camera->BF();
  const Eigen::Matrix3d Rwf = Twf.block<3, 3>(0, 0), Rwr = Twr.block<3, 3>(0, 0);
  const Eigen::Vector3d twf = Twf.block<3, 1>(0, 3), twr = Twr.block<3, 1>(0, 3);

  Matrix6d H = Matrix6d::Zero();
  std::vector<double> normalized_errors;
  for(size_t i = 0; i < mappoints.size(); i++){
    const MappointPtr& mpt = mappoints[i];
    if(!mpt || !mpt->IsValid()) continue;
    Eigen::Vector3d keypoint;
    if(!frame->GetKeypointPosition(i, keypoint)) continue;
    const Eigen::Vector3d pw = mpt->GetPosition();
    const Eigen::Vector3d pf = Rwf.transpose() * (pw - twf);
    if(pf(2) < 0.05) continue;

    // information of the point from its other observations (pixel noise: 1)
    Eigen::Matrix3d Hp = Eigen::Matrix3d::Identity() * 1e-6;
    Eigen::Vector3d first_center, ray;
    double base_line = 0;   // of the triangulation, perpendicular to the ray
    bool first = true;
    for(const auto& kv : mpt->GetAllObversers()){
      if(kv.first == frame->GetFrameId() || kv.second < 0) continue;
      auto it = keyframes.find(kv.first);
      if(it == keyframes.end() || !it->second) continue;
      Eigen::Vector3d observation;
      if(!it->second->GetKeypointPosition(kv.second, observation)) continue;
      const Eigen::Matrix4d& Twk = it->second->GetPose();
      const Eigen::Vector3d pk = Twk.block<3, 3>(0, 0).transpose() * (pw - Twk.block<3, 1>(0, 3));
      if(pk(2) < 0.05) continue;
      const Eigen::Matrix3d J = ProjectionJacobian(pk, fx, fy, bf, observation(2) > 0) * Twk.block<3, 3>(0, 0).transpose();
      Hp += J.transpose() * J;
      const Eigen::Vector3d center = Twk.block<3, 1>(0, 3);
      if(first){
        first_center = center;
        ray = (pw - center).normalized();
        first = false;
      }
      base_line = std::max(base_line, ray.cross(center - first_center).norm());
      if(observation(2) > 0) base_line = std::max(base_line, bf / fx);
    }

    if(first) continue;
    // The depth also has an error that does not average out over the observations (calibration, matching). For points with a
    // parallax of a few pixels it dominates, and such points would pretend to fix the translation.
    Eigen::Matrix3d point_covariance = Hp.inverse();
    const double depth = (pw - first_center).norm();
    const double parallax = std::max(1e-3, fx * base_line / depth);   // pixel
    const double depth_error = depth * kParallaxError / parallax;
    point_covariance += depth_error * depth_error * ray * ray.transpose();

    const bool stereo = keypoint(2) > 0;
    const int dim = stereo ? 3 : 2;
    const Eigen::Matrix3d J_pf = ProjectionJacobian(pf, fx, fy, bf, stereo);
    const Eigen::Matrix3d J_pw = J_pf * Rwf.transpose();
    Eigen::Matrix3d S = Eigen::Matrix3d::Identity() + J_pw * point_covariance * J_pw.transpose();
    const Eigen::MatrixXd W = S.topLeftCorner(dim, dim).inverse();

    // p_f = Rfr * Exp(w) * (p_r - t_rf - v), w and v: error of the pose of the frame in the reference frame
    const Eigen::Matrix3d Rfr = Rwf.transpose() * Rwr;
    const Eigen::Vector3d p = Rwr.transpose() * (pw - twf);
    Eigen::Matrix<double, 3, 6> J;
    J.leftCols<3>() = -J_pf * Rfr * Hat(p);
    J.rightCols<3>() = -J_pf * Rfr;
    H += J.topRows(dim).transpose() * W * J.topRows(dim);

    Eigen::Vector3d error;
    error << keypoint(0) - (fx * pf(0) / pf(2) + cx), keypoint(1) - (fy * pf(1) / pf(2) + cy),
        keypoint(2) - (fx * pf(0) / pf(2) + cx - bf / pf(2));
    normalized_errors.push_back((error.head(dim).transpose() * W * error.head(dim)).value() / dim);
  }
  if(normalized_errors.size() < 6) return false;

  Eigen::SelfAdjointEigenSolver<Matrix6d> eigen_solver(H);
  if(eigen_solver.info() != Eigen::Success || eigen_solver.eigenvalues()(0) < 1e-6) return false;
  // The errors can be larger than the assumed pixel noise, and they are not independent: on EuRoC and GrandTour the error
  // of such poses is about 3 times the one for independent errors.
  double sum = 0;
  for(double e : normalized_errors) sum += e;
  const double variance = std::max(1.0, sum / normalized_errors.size());
  covariance = 9.0 * variance * H.inverse();
  return covariance.allFinite();
}
