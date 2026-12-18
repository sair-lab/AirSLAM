#ifndef STATE_PRIOR_H_
#define STATE_PRIOR_H_

#include <Eigen/Core>
#include <g2o/core/base_multi_edge.h>

#include "frame.h"
#include "g2o_optimization/types.h"

// prior (types.h: StatePrior) on pose, velocity, gyroscope bias and accelerometer bias of one keyframe
class EdgeStatePrior : public g2o::BaseMultiEdge<15, Eigen::Matrix<double, 15, 1>> {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  explicit EdgeStatePrior(const StatePrior& prior);

  virtual bool read(std::istream& is){return false;}
  virtual bool write(std::ostream& os) const{return false;}
  void computeError();
  void linearizeOplus();

  StatePrior prior;
};

// The local map optimization moves on by one keyframe: state 0 (the oldest keyframe) is marginalized.
// Returns the prior of state 1 from the IMU factor between them, the prior of state 0 and H_image, the information of
// pose 0 from its image observations (body-frame right perturbation: rotation, translation). pose0_free: pose 0 was not
// fixed in the optimization. nullptr: no usable prior (long or missing IMU interval, or the result is far from state 1).
StatePriorPtr MarginalizeState(FramePtr frame0, FramePtr frame1, const StatePrior& prior0, bool pose0_free,
    const Eigen::Matrix<double, 6, 6>& H_image);

// loose prior around the current state of a keyframe, which starts the chain of priors
StatePrior LooseStatePrior(FramePtr frame);

#endif  // STATE_PRIOR_H_
