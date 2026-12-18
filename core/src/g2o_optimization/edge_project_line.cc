#include <Eigen/Core> 
#include <Eigen/Geometry> 
#include <opencv2/core/eigen.hpp>
#include <g2o/types/slam3d/isometry3d_mappings.h>

#include "g2o_optimization/edge_project_line.h"
#include "imu.h"

namespace {

typedef Eigen::Matrix<double, 3, 4> Matrix34d;
typedef Eigen::Matrix<double, 3, 6> Matrix36d;

// moment w and direction d of a line in the camera frame, and their Jacobians with respect to the line update
// (VertexLine3D: rotation of the orthonormal frame, distance angle) and the pose update (VIPose: rotation, translation)
struct CameraLine{
  Eigen::Vector3d w, d;
  Matrix34d dw_dline, dd_dline;
  Matrix36d dw_dpose, dd_dpose;

  CameraLine(const g2o::Line3D& line, const VIPose& pose){
    const double d_norm_inv = 1.0 / line.d().norm();
    const Eigen::Vector3d ww = line.w() * d_norm_inv, dw = line.d() * d_norm_inv;
    d = pose.Rcw * dw;
    w = pose.Rcw * ww + pose.tcw.cross(d);

    // w = m * u1, d = u2 in the world frame
    const double m = ww.norm();
    const Eigen::Vector3d u1 = ww / m, u2 = dw, u3 = u1.cross(u2);
    Matrix34d dww, ddw;
    dww << Eigen::Vector3d::Zero(), -2.0 * m * u3, 2.0 * m * u2, -(1.0 + m * m) * u1;
    ddw << 2.0 * u3, Eigen::Vector3d::Zero(), -2.0 * u1, Eigen::Vector3d::Zero();
    dd_dline = pose.Rcw * ddw;
    dw_dline = pose.Rcw * dww + Hat(pose.tcw) * dd_dline;

    // w = Rcb * wb + tcb x (Rcb * db), where wb and db are the line in the body frame
    const Eigen::Vector3d db = pose.Rwb.transpose() * dw;
    const Eigen::Vector3d wb = pose.Rwb.transpose() * (ww - pose.twb.cross(dw));
    const Eigen::Matrix3d Rcb_db_hat = pose.Rcb * Hat(db);
    dd_dpose << Rcb_db_hat, Eigen::Matrix3d::Zero();
    dw_dpose << pose.Rcb * Hat(wb) + Hat(pose.tcb) * Rcb_db_hat, Rcb_db_hat;
  }

  // the same line in a camera which is shifted by b along the x axis
  void ShiftX(double b){
    w += Eigen::Vector3d(0, b * d(2), -b * d(1));
    dw_dline.row(1) += b * dd_dline.row(2);
    dw_dline.row(2) -= b * dd_dline.row(1);
    dw_dpose.row(1) += b * dd_dpose.row(2);
    dw_dpose.row(2) -= b * dd_dpose.row(1);
  }
};

// distances of two image points (obs) to the projection of the line with moment w: derivative with respect to w
Eigen::Matrix<double, 2, 3> PointLineDistanceJacobian(const Eigen::Vector4d& obs, const Eigen::Vector3d& w,
    double fx, double fy, const Eigen::Vector3d& Kv){
  const Eigen::Vector3d l(fy * w(0), fx * w(1), Kv.dot(w));
  const double norm_inv = 1.0 / l.head<2>().norm();
  Eigen::Matrix<double, 2, 3> J;
  for(int i = 0; i < 2; i++){
    const double distance = (obs(2 * i) * l(0) + obs(2 * i + 1) * l(1) + l(2)) * norm_inv;
    const double a = (obs(2 * i) - distance * l(0) * norm_inv) * norm_inv;
    const double b = (obs(2 * i + 1) - distance * l(1) * norm_inv) * norm_inv;
    J.row(i) = norm_inv * Kv.transpose();
    J(i, 0) += a * fy;
    J(i, 1) += b * fx;
  }
  return J;
}

}  // namespace

// monocular line
EdgeSE3ProjectLine::EdgeSE3ProjectLine()
    : g2o::BaseBinaryEdge<2, Eigen::Vector4d, VertexLine3D, VertexVIPose>() {}

bool EdgeSE3ProjectLine::read(std::istream &is) {
  g2o::internal::readVector(is, _measurement);
  return readInformationMatrix(is);
}

bool EdgeSE3ProjectLine::write(std::ostream &os) const {
  g2o::internal::writeVector(os, measurement());
  return writeInformationMatrix(os);
}

void EdgeSE3ProjectLine::computeError() {
  const VertexVIPose *v1 =
      static_cast<const VertexVIPose *>(_vertices[1]);
  const VertexLine3D *v2 = static_cast<const VertexLine3D *>(_vertices[0]);

  Eigen::Vector4d obs(_measurement);
  Eigen::Vector3d line_2d = cam_project(g2o::internal::fromSE3Quat(v1->estimate().Tcw) * v2->estimate());

  double line_2d_norm = line_2d.head(2).norm();
  Eigen::Vector2d error;
  error(0) = obs(0) * line_2d(0) + obs(1) * line_2d(1) + line_2d(2);
  error(1) = obs(2) * line_2d(0) + obs(3) * line_2d(1) + line_2d(2);
  _error = error / line_2d_norm;
}

void EdgeSE3ProjectLine::linearizeOplus() {
  const VertexLine3D *vl = static_cast<const VertexLine3D *>(_vertices[0]);
  const VertexVIPose *vp = static_cast<const VertexVIPose *>(_vertices[1]);
  const CameraLine line(vl->estimate(), vp->estimate());
  const Eigen::Matrix<double, 2, 3> J = PointLineDistanceJacobian(_measurement, line.w, fx, fy, Kv);
  _jacobianOplusXi = J * line.dw_dline;
  _jacobianOplusXj = J * line.dw_dpose;
}

Eigen::Vector3d EdgeSE3ProjectLine::cam_project(const g2o::Line3D& line) const {
  Eigen::Vector3d w = line.w();
  Eigen::Vector3d line_2d;
  line_2d(0) = fy * w(0);
  line_2d(1) = fx * w(1);
  line_2d(2) = Kv.transpose() * w;

  return line_2d;
}


// stereo line
EdgeStereoSE3ProjectLine::EdgeStereoSE3ProjectLine()
    : g2o::BaseBinaryEdge<4, Vector8d, VertexLine3D, VertexVIPose>() {}

bool EdgeStereoSE3ProjectLine::read(std::istream &is) {
  g2o::internal::readVector(is, _measurement);
  return readInformationMatrix(is);
}

bool EdgeStereoSE3ProjectLine::write(std::ostream &os) const {
  g2o::internal::writeVector(os, measurement());
  return writeInformationMatrix(os);
}

void EdgeStereoSE3ProjectLine::computeError() {
  const VertexVIPose *v1 =
      static_cast<const VertexVIPose *>(_vertices[1]);
  const VertexLine3D *v2 = static_cast<const VertexLine3D *>(_vertices[0]);
  Vector8d obs(_measurement);
  Eigen::Vector4d error;
  g2o::Isometry3 T_left = g2o::internal::fromSE3Quat(v1->estimate().Tcw);
  Eigen::Vector3d line_2d_left = cam_project(T_left * v2->estimate());
  double line_2d_norm_left = line_2d_left.head(2).norm();
  error(0) = (obs(0) * line_2d_left(0) + obs(1) * line_2d_left(1) + line_2d_left(2)) / line_2d_norm_left;
  error(1) = (obs(2) * line_2d_left(0) + obs(3) * line_2d_left(1) + line_2d_left(2)) / line_2d_norm_left;

  g2o::Isometry3 T_right(T_left);
  T_right(0, 3) -= b;

  Eigen::Vector3d line_2d_right = cam_project(T_right * v2->estimate());
  double line_2d_norm_right = line_2d_right.head(2).norm();
  error(2) = (obs(4) * line_2d_right(0) + obs(5) * line_2d_right(1) + line_2d_right(2)) / line_2d_norm_right;
  error(3) = (obs(6) * line_2d_right(0) + obs(7) * line_2d_right(1) + line_2d_right(2)) / line_2d_norm_right;
  _error = error;
}

void EdgeStereoSE3ProjectLine::linearizeOplus() {
  const VertexLine3D *vl = static_cast<const VertexLine3D *>(_vertices[0]);
  const VertexVIPose *vp = static_cast<const VertexVIPose *>(_vertices[1]);
  CameraLine line(vl->estimate(), vp->estimate());
  Eigen::Matrix<double, 2, 3> J = PointLineDistanceJacobian(_measurement.head<4>(), line.w, fx, fy, Kv);
  _jacobianOplusXi.topRows<2>() = J * line.dw_dline;
  _jacobianOplusXj.topRows<2>() = J * line.dw_dpose;

  line.ShiftX(b);
  J = PointLineDistanceJacobian(_measurement.tail<4>(), line.w, fx, fy, Kv);
  _jacobianOplusXi.bottomRows<2>() = J * line.dw_dline;
  _jacobianOplusXj.bottomRows<2>() = J * line.dw_dpose;
}

Eigen::Vector3d EdgeStereoSE3ProjectLine::cam_project(const g2o::Line3D& line) const {
  Eigen::Vector3d w = line.w();
  Eigen::Vector3d line_2d;
  line_2d(0) = fy * w(0);
  line_2d(1) = fx * w(1);
  line_2d(2) = Kv.transpose() * w;
  return line_2d;
}
