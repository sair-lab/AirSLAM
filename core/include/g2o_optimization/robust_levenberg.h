#ifndef ROBUST_LEVENBERG_H_
#define ROBUST_LEVENBERG_H_

#include <algorithm>
#include <cmath>
#include <memory>

#include <g2o/core/optimization_algorithm_levenberg.h>
#include <g2o/core/solver.h>
#include <g2o/core/sparse_optimizer.h>

#include "stage_times.h"

// Levenberg-Marquardt of g2o, with the same damping strategy, but
// - a step is only taken if the linear system was solved and the error is finite and decreases. After a failed Cholesky
//   decomposition g2o rates the step with the content of an uninitialized solution vector and can accept it.
// - after a rejected step the errors of the edges belong to the current estimate again. g2o leaves the errors of the
//   rejected step (possibly NaN), which the inlier checks after optimize() would use.
class RobustLevenberg : public g2o::OptimizationAlgorithmLevenberg {
 public:
  explicit RobustLevenberg(std::unique_ptr<g2o::Solver> solver) : g2o::OptimizationAlgorithmLevenberg(std::move(solver)) {
    setWriteDebug(false);   // no debug.txt after a failed decomposition
  }

  SolverResult solve(int iteration, bool online = false) override {
    if (iteration == 0 && !online && !_solver.buildStructure()) return Fail;

    _optimizer->computeActiveErrors();
    const double current_chi2 = _optimizer->activeRobustChi2();
    _solver.buildSystem();
    if (iteration == 0) {
      _currentLambda = computeLambdaInit();
      _ni = 2;
    }

    bool accepted = false;
    for (_levenbergIterations = 0; !accepted && _levenbergIterations < maxTrialsAfterFailure(); ++_levenbergIterations) {
      if (_levenbergIterations > 0 && _optimizer->terminate()) break;
      _optimizer->push();
      _solver.setLambda(_currentLambda, true);
      const bool solved = _solver.solve();
      if (solved) _optimizer->update(_solver.x());
      _solver.restoreDiagonal();

      double gain_ratio = 0;   // decrease of the error / decrease expected from the linear model
      if (solved) {
        _optimizer->computeActiveErrors();
        const double chi2 = _optimizer->activeRobustChi2();
        const double expected = computeScale() + 1e-3;
        if (std::isfinite(chi2) && std::isfinite(expected) && expected > 0) gain_ratio = (current_chi2 - chi2) / expected;
      } else {
        GlobalStageTimes().Count("optimizer_decomposition_failed");
      }

      accepted = gain_ratio > 0;
      if (accepted) {
        const double scale = std::min(1.0 - std::pow(2 * gain_ratio - 1, 3), _goodStepUpperScale);
        _currentLambda *= std::max(_goodStepLowerScale, scale);
        _ni = 2;
        _optimizer->discardTop();
      } else {
        _currentLambda *= _ni;
        _ni *= 2;
        _optimizer->pop();
        if (!std::isfinite(_currentLambda)) break;
      }
    }
    if (accepted) return OK;
    _optimizer->computeActiveErrors();
    return Terminate;
  }
};

#endif  // ROBUST_LEVENBERG_H_
