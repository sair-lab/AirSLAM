#include <Eigen/Core> 
#include <Eigen/Geometry> 
#include <opencv2/core/eigen.hpp>
#include <g2o/types/slam3d/isometry3d_mappings.h>

#include "utils.h"
#include "camera.h"
#include "g2o_optimization/edge_imu.h"
#include "g2o_optimization/vertex_imu.h"
#include "g2o_optimization/vertex_vi_pose.h"

EdgeIMU::EdgeIMU(PreinterationPtr preinteration_): preinteration(preinteration_){
  resize(7);
  g << 0, 0, -Camera::IMU_G_VALUE;

  Matrix9d info = preinteration->Cov.block<9,9>(0,0).cast<double>().inverse();
  info = (info + info.transpose()) / 2;
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double,9,9> > es(info);
  Vector9d eigs = es.eigenvalues();
  for(int i=0; i<9; i++){
    if(eigs[i] < 1e-12) eigs[i]=0;
  }

  info = es.eigenvectors()*eigs.asDiagonal()*es.eigenvectors().transpose();
  setInformation(info);
  // std::cout << "info = " << info << std::endl;
}

void EdgeIMU::computeError() {
  const VertexVIPose* vp1 = static_cast<const VertexVIPose*>(_vertices[0]);
  const VertexVelocity* vv1= static_cast<const VertexVelocity*>(_vertices[1]);
  const VertexGyrBias* vg2= static_cast<const VertexGyrBias*>(_vertices[2]);
  const VertexAccBias* va2= static_cast<const VertexAccBias*>(_vertices[3]);
  const VertexVIPose* vp2 = static_cast<const VertexVIPose *>(_vertices[4]);
  const VertexVelocity* vv2= static_cast<const VertexVelocity*>(_vertices[5]);
  const VertexGDirection* vg = static_cast<const VertexGDirection*>(_vertices[6]);

  const Eigen::Vector3d gyr_bias = vg2->estimate();
  const Eigen::Vector3d acc_bias = va2->estimate();
  const Eigen::Matrix3d dR = preinteration->GetDeltaRotation(gyr_bias);
  const Eigen::Vector3d dV = preinteration->GetDeltaVelocity(gyr_bias, acc_bias);
  const Eigen::Vector3d dP = preinteration->GetDeltaPosition(gyr_bias, acc_bias);

  Eigen::Vector3d gw = vg->estimate().Rwg * g;
  double dt = preinteration->dT;
  Eigen::Vector3d er;

  SO3Log(dR.transpose()*vp1->estimate().Rwb.transpose()*vp2->estimate().Rwb, er);
  Eigen::Vector3d ev = vp1->estimate().Rwb.transpose() * (vv2->estimate() - vv1->estimate() - gw*dt) - dV;
  Eigen::Vector3d ep = vp1->estimate().Rwb.transpose() * (vp2->estimate().twb - vp1->estimate().twb - vv1->estimate()*dt - gw*dt*dt/2) - dP;

  _error << er, ev, ep;

  // std::cout << "---------------------------- EdgeIMU::computeError ------------------------------------" << std::endl;
  // std::cout << "id1 = " << vp1->id() << ", id2 = " << vp2->id() << std::endl;
  // std::cout << "vp1->estimate().twb = " << vp1->estimate().twb.transpose() << std::endl;
  // std::cout << "vp2->estimate().twb = " << vp2->estimate().twb.transpose() << std::endl;
  // std::cout << "vv1->estimate().twb = " << vv1->estimate().transpose() << std::endl;
  // std::cout << "dt = " << dt << std::endl;
  // std::cout << "gw = " << gw << std::endl;
  // std::cout << "dP = " << dP.transpose() << std::endl;

  // Eigen::Vector3d ep_tmp1 = vp2->estimate().twb - vp1->estimate().twb - vv1->estimate()*dt - gw*dt*dt/2;
  // std::cout << "ep_tmp1 = " << ep_tmp1.transpose() << std::endl;

  // std::cout << "ep_tmp1.norm() = " << ep_tmp1.norm() << std::endl;
  // std::cout << "dP.norm() = " << dP.norm() << std::endl;


  // // std::cout << "vg->estimate().Rwg = " << vg->estimate().Rwg << std::endl;
  // std::cout << "acc_bias = " << acc_bias.transpose() << std::endl;


  // std::cout << "frame_id = " << vp2->id() << std::endl;
  // std::cout << "er = " << er.transpose() << ", ev = " << ev.transpose() << ", ep = " << ep.transpose() << std::endl;
  // std::cout << "v = " << vv2->estimate().transpose() << ", p = " << vp2->estimate().twb.transpose() << std::endl;
  // std::cout << "---------------------------------------------------------------------------------------" << std::endl;
}

void EdgeIMU::linearizeOplus() {
  const VIPose& pose1 = static_cast<const VertexVIPose*>(_vertices[0])->estimate();
  const Eigen::Vector3d& v1 = static_cast<const VertexVelocity*>(_vertices[1])->estimate();
  const Eigen::Vector3d& gyr_bias = static_cast<const VertexGyrBias*>(_vertices[2])->estimate();
  const VIPose& pose2 = static_cast<const VertexVIPose*>(_vertices[4])->estimate();
  const Eigen::Vector3d& v2 = static_cast<const VertexVelocity*>(_vertices[5])->estimate();
  const Eigen::Matrix3d& Rwg = static_cast<const VertexGDirection*>(_vertices[6])->estimate().Rwg;

  const double dt = preinteration->dT;
  const Eigen::Vector3d gw = Rwg * g;
  const Eigen::Matrix3d Rbw1 = pose1.Rwb.transpose();
  const Eigen::Matrix3d Rb1b2 = Rbw1 * pose2.Rwb;
  const Eigen::Matrix3d E = preinteration->GetDeltaRotation(gyr_bias).transpose() * Rb1b2;
  Eigen::Vector3d er;
  SO3Log(E, er);
  const Eigen::Matrix3d Jr_inv = InverseRightJacobian(er);

  // rows: rotation, velocity, position
  for(size_t i = 0; i < _jacobianOplus.size(); i++) _jacobianOplus[i].setZero();

  // pose 1 (rotation, translation) and velocity 1
  _jacobianOplus[0].block<3, 3>(0, 0) = -Jr_inv * Rb1b2.transpose();
  _jacobianOplus[0].block<3, 3>(3, 0) = Hat(Rbw1 * (v2 - v1 - gw * dt));
  _jacobianOplus[0].block<3, 3>(6, 0) = Hat(Rbw1 * (pose2.twb - pose1.twb - v1 * dt - gw * dt * dt / 2));
  _jacobianOplus[0].block<3, 3>(6, 3) = -Eigen::Matrix3d::Identity();
  _jacobianOplus[1].block<3, 3>(3, 0) = -Rbw1;
  _jacobianOplus[1].block<3, 3>(6, 0) = -Rbw1 * dt;

  // biases
  _jacobianOplus[2].block<3, 3>(0, 0) = -Jr_inv * E.transpose()
      * RightJacobian(preinteration->JRg * (gyr_bias - preinteration->bg)) * preinteration->JRg;
  _jacobianOplus[2].block<3, 3>(3, 0) = -preinteration->JVg;
  _jacobianOplus[2].block<3, 3>(6, 0) = -preinteration->JPg;
  _jacobianOplus[3].block<3, 3>(3, 0) = -preinteration->JVa;
  _jacobianOplus[3].block<3, 3>(6, 0) = -preinteration->JPa;

  // pose 2 and velocity 2
  _jacobianOplus[4].block<3, 3>(0, 0) = Jr_inv;
  _jacobianOplus[4].block<3, 3>(6, 3) = Rb1b2;
  _jacobianOplus[5].block<3, 3>(3, 0) = Rbw1;

  // gravity direction
  const Eigen::Matrix<double, 3, 2> J_gravity = (Rbw1 * Rwg * Hat(g)).leftCols<2>();
  _jacobianOplus[6].block<3, 2>(3, 0) = J_gravity * dt;
  _jacobianOplus[6].block<3, 2>(6, 0) = J_gravity * dt * dt / 2;
}

void EdgeIMU::PrintError() {
  const VertexVIPose* vp1 = static_cast<const VertexVIPose*>(_vertices[0]);
  const VertexVelocity* vv1= static_cast<const VertexVelocity*>(_vertices[1]);
  const VertexGyrBias* vg2= static_cast<const VertexGyrBias*>(_vertices[2]);
  const VertexAccBias* va2= static_cast<const VertexAccBias*>(_vertices[3]);
  const VertexVIPose* vp2 = static_cast<const VertexVIPose *>(_vertices[4]);
  const VertexVelocity* vv2= static_cast<const VertexVelocity*>(_vertices[5]);
  const VertexGDirection* vg = static_cast<const VertexGDirection*>(_vertices[6]);

  const Eigen::Vector3d gyr_bias = vg2->estimate();
  const Eigen::Vector3d acc_bias = va2->estimate();
  const Eigen::Matrix3d dR = preinteration->GetDeltaRotation(gyr_bias);
  const Eigen::Vector3d dV = preinteration->GetDeltaVelocity(gyr_bias, acc_bias);
  const Eigen::Vector3d dP = preinteration->GetDeltaPosition(gyr_bias, acc_bias);

  Eigen::Vector3d gw = vg->estimate().Rwg * g;
  double dt = preinteration->dT;
  Eigen::Vector3d er;

  SO3Log(dR.transpose()*vp1->estimate().Rwb.transpose()*vp2->estimate().Rwb, er);
  Eigen::Vector3d ev = vp1->estimate().Rwb.transpose() * (vv2->estimate() - vv1->estimate() - gw*dt) - dV;
  Eigen::Vector3d ep = vp1->estimate().Rwb.transpose() * (vp2->estimate().twb - vp1->estimate().twb - vv1->estimate()*dt - gw*dt*dt/2) - dP;

  // std::cout << "---------------------------- EdgeIMU::computeError ------------------------------------" << std::endl;
  // std::cout << "id1 = " << vp1->id() << ", id2 = " << vp2->id() << std::endl;
  // std::cout << "vp1->estimate().twb = " << vp1->estimate().twb.transpose() << std::endl;
  // std::cout << "vp2->estimate().twb = " << vp2->estimate().twb.transpose() << std::endl;
  // std::cout << "vv1->estimate().twb = " << vv1->estimate().transpose() << std::endl;
  // std::cout << "dt = " << dt << std::endl;
  // std::cout << "gw = " << gw << std::endl;
  // std::cout << "dP = " << dP.transpose() << std::endl;

  // Eigen::Vector3d ep_tmp1 = vp2->estimate().twb - vp1->estimate().twb - vv1->estimate()*dt - gw*dt*dt/2;
  // std::cout << "ep_tmp1 = " << ep_tmp1.transpose() << std::endl;

  // std::cout << "ep_tmp1.norm() = " << ep_tmp1.norm() << std::endl;
  // std::cout << "dP.norm() = " << dP.norm() << std::endl;


  // // std::cout << "vg->estimate().Rwg = " << vg->estimate().Rwg << std::endl;
  // std::cout << "acc_bias = " << acc_bias.transpose() << std::endl;

  // std::cout << "frame_id = " << vp2->id() << std::endl;
  std::cout << "er = " << er.transpose() << ", ev = " << ev.transpose() << ", ep = " << ep.transpose() << std::endl;
  // std::cout << "v = " << vv2->estimate().transpose() << ", p = " << vp2->estimate().twb.transpose() << std::endl;
  // std::cout << "---------------------------------------------------------------------------------------" << std::endl;
}

void EdgeGyr::computeError(){
  const VertexGyrBias* vg1= static_cast<const VertexGyrBias*>(_vertices[0]);
  const VertexGyrBias* vg2= static_cast<const VertexGyrBias*>(_vertices[1]);
  _error = vg2->estimate() - vg1->estimate();

  // std::cout << "---------------------------- EdgeGyr::computeError ------------------------------------" << std::endl;
  // std::cout << "id1 = " << vg1->id() << ", id2 = " << vg2->id() << std::endl;
  // std::cout << "vg2->estimate() = " << vg2->estimate().transpose() << ", vg1->estimate() = " << vg1->estimate().transpose() << ", _error = " << _error.transpose() << std::endl;
  // std::cout << "---------------------------------------------------------------------------------------" << std::endl;
}

void EdgeGyr::linearizeOplus(){
  _jacobianOplusXi = -Eigen::Matrix3d::Identity();
  _jacobianOplusXj.setIdentity();
}

void EdgeAcc::computeError(){
  const VertexAccBias* va1= static_cast<const VertexAccBias*>(_vertices[0]);
  const VertexAccBias* va2= static_cast<const VertexAccBias*>(_vertices[1]);
  _error = va2->estimate() - va1->estimate();
}

void EdgeAcc::linearizeOplus(){
  _jacobianOplusXi = -Eigen::Matrix3d::Identity();
  _jacobianOplusXj.setIdentity();
}
