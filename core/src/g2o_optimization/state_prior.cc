#include "g2o_optimization/state_prior.h"

#include <Eigen/Dense>

#include "camera.h"
#include "imu.h"
#include "utils.h"
#include "g2o_optimization/vertex_imu.h"
#include "g2o_optimization/vertex_vi_pose.h"

typedef Eigen::Matrix<double, 15, 15> Matrix15d;
typedef Eigen::Matrix<double, 15, 1> Vector15d;

EdgeStatePrior::EdgeStatePrior(const StatePrior& prior_): prior(prior_){
  resize(4);
  setInformation(prior.info);
}

void EdgeStatePrior::computeError(){
  const VIPose& pose = static_cast<const VertexVIPose*>(_vertices[0])->estimate();
  Eigen::Vector3d er;
  SO3Log(prior.R.transpose() * pose.Rwb, er);
  _error << er, prior.R.transpose() * (pose.twb - prior.p),
      static_cast<const VertexVelocity*>(_vertices[1])->estimate() - prior.v,
      static_cast<const VertexGyrBias*>(_vertices[2])->estimate() - prior.bg,
      static_cast<const VertexAccBias*>(_vertices[3])->estimate() - prior.ba;
}

void EdgeStatePrior::linearizeOplus(){
  const VIPose& pose = static_cast<const VertexVIPose*>(_vertices[0])->estimate();
  Eigen::Vector3d er;
  SO3Log(prior.R.transpose() * pose.Rwb, er);
  for(size_t i = 0; i < _jacobianOplus.size(); i++) _jacobianOplus[i].setZero();
  _jacobianOplus[0].block<3, 3>(0, 0) = InverseRightJacobian(er);
  _jacobianOplus[0].block<3, 3>(3, 3) = prior.R.transpose() * pose.Rwb;
  for(int i = 1; i < 4; i++) _jacobianOplus[i].block<3, 3>(3 + 3 * i, 0).setIdentity();
}

namespace {

// body pose, velocity and biases; the perturbation is ordered rotation, translation (both body frame), v, bg, ba
struct NavState{
  Eigen::Matrix3d R;
  Eigen::Vector3d p, v, bg, ba;

  explicit NavState(FramePtr frame){
    const Eigen::Matrix4d Twb = frame->IMUPose();
    R = Twb.block<3, 3>(0, 0);
    p = Twb.block<3, 1>(0, 3);
    v = frame->GetVelocity();
    frame->GetBias(bg, ba);
  }

  NavState Plus(const Vector15d& d) const{
    NavState s = *this;
    Eigen::Matrix3d dR;
    SO3Exp(d.segment<3>(0), dR);
    s.p += R * d.segment<3>(3);
    s.R = NormalizeRotation(R * dR);
    s.v += d.segment<3>(6);
    s.bg += d.segment<3>(9);
    s.ba += d.segment<3>(12);
    return s;
  }
};

// error of EdgeIMU (gravity along -z) and of the bias random walk
Vector15d IMUError(const NavState& s0, const NavState& s1, const PreinterationPtr& preinteration){
  const Eigen::Vector3d gw(0, 0, -Camera::IMU_G_VALUE);
  const double dt = preinteration->dT;
  Eigen::Vector3d er;
  SO3Log(preinteration->GetDeltaRotation(s1.bg).transpose() * s0.R.transpose() * s1.R, er);
  Vector15d error;
  error << er,
      s0.R.transpose() * (s1.v - s0.v - gw * dt) - preinteration->GetDeltaVelocity(s1.bg, s1.ba),
      s0.R.transpose() * (s1.p - s0.p - s0.v * dt - 0.5 * gw * dt * dt) - preinteration->GetDeltaPosition(s1.bg, s1.ba),
      s1.bg - s0.bg, s1.ba - s0.ba;
  return error;
}

}  // namespace

StatePriorPtr MarginalizeState(FramePtr frame0, FramePtr frame1, const StatePrior& prior0, bool pose0_free,
    const Eigen::Matrix<double, 6, 6>& H_image){
  PreinterationPtr preinteration = frame1->GetIMUPreinteration();
  if(!preinteration || !preinteration->Valid() || preinteration->dT > 2.0) return nullptr;

  const NavState s0(frame0), s1(frame1);
  Matrix15d W = Matrix15d::Zero();
  W.block<9, 9>(0, 0) = preinteration->Cov.block<9, 9>(0, 0).inverse();
  W.block<3, 3>(9, 9) = preinteration->Cov.block<3, 3>(9, 9).inverse();
  W.block<3, 3>(12, 12) = preinteration->Cov.block<3, 3>(12, 12).inverse();

  const Vector15d r = IMUError(s0, s1, preinteration);
  Matrix15d J0, J1;
  const double h = 1e-6;
  for(int i = 0; i < 15; i++){
    Vector15d d = Vector15d::Zero();
    d(i) = h;
    J0.col(i) = (IMUError(s0.Plus(d), s1, preinteration) - IMUError(s0.Plus(-d), s1, preinteration)) / (2 * h);
    J1.col(i) = (IMUError(s0, s1.Plus(d), preinteration) - IMUError(s0, s1.Plus(-d), preinteration)) / (2 * h);
  }

  Matrix15d H00 = J0.transpose() * W * J0 + prior0.info;
  H00.block<6, 6>(0, 0) += H_image;
  const Matrix15d H01 = J0.transpose() * W * J1;
  const Matrix15d H11 = J1.transpose() * W * J1;

  // Gradient of state 0 from the IMU factor and the prior. The gradient of the image observations is not computed: a
  // free pose is at the optimum, where the sum of all parts is zero.
  Eigen::Vector3d er0;
  SO3Log(prior0.R.transpose() * s0.R, er0);
  Vector15d e0;
  e0 << er0, prior0.R.transpose() * (s0.p - prior0.p), s0.v - prior0.v, s0.bg - prior0.bg, s0.ba - prior0.ba;
  Vector15d b0 = J0.transpose() * W * r + prior0.info * e0;
  if(pose0_free) b0.head<6>().setZero();

  // Schur complement
  Eigen::LDLT<Matrix15d> H00_ldlt(H00);
  const Vector15d b1 = J1.transpose() * W * r - H01.transpose() * H00_ldlt.solve(b0);
  Matrix15d info = H11 - H01.transpose() * H00_ldlt.solve(H01);
  info = 0.5 * (info + info.transpose()).eval();
  Eigen::SelfAdjointEigenSolver<Matrix15d> solver(info);
  Vector15d eigenvalues = solver.eigenvalues(), inverse_eigenvalues;
  for(int i = 0; i < 15; i++){
    const bool valid = eigenvalues(i) > 1e-6;
    if(!valid) eigenvalues(i) = 0;
    inverse_eigenvalues(i) = valid ? 1.0 / eigenvalues(i) : 0;
  }
  info = solver.eigenvectors() * eigenvalues.asDiagonal() * solver.eigenvectors().transpose();
  const Vector15d delta = -(solver.eigenvectors() * inverse_eigenvalues.asDiagonal() * solver.eigenvectors().transpose() * b1);
  if(!delta.allFinite() || !info.allFinite()) return nullptr;

  // far from the estimate (0.05 rad, 0.2 m, 0.5 m/s): the image and the IMU information do not agree
  if(delta.segment<3>(0).norm() > 0.05 || delta.segment<3>(3).norm() > 0.2 || delta.segment<3>(6).norm() > 0.5) return nullptr;

  const NavState mean = s1.Plus(delta);
  StatePriorPtr prior = std::make_shared<StatePrior>();
  prior->frame_id = frame1->GetFrameId();
  prior->R = mean.R;
  prior->p = mean.p;
  prior->v = mean.v;
  prior->bg = mean.bg;
  prior->ba = mean.ba;
  prior->info = info;
  return prior;
}

StatePrior LooseStatePrior(FramePtr frame){
  const NavState s(frame);
  StatePrior prior;
  prior.frame_id = frame->GetFrameId();
  prior.R = s.R;
  prior.p = s.p;
  prior.v = s.v;
  prior.bg = s.bg;
  prior.ba = s.ba;
  Vector15d sigma;
  sigma << Eigen::Vector3d::Constant(0.005), Eigen::Vector3d::Constant(0.01), Eigen::Vector3d::Constant(0.05),
      Eigen::Vector3d::Constant(0.005), Eigen::Vector3d::Constant(0.05);
  prior.info = sigma.cwiseAbs2().cwiseInverse().asDiagonal();
  return prior;
}
