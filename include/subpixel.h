#ifndef SUBPIXEL_H_
#define SUBPIXEL_H_

#include <algorithm>
#include <cmath>
#include <Eigen/Core>

// Sub-pixel keypoint refinement. features rows 1 and 2 hold integer keypoint positions (local maxima of the heat map,
// in heat map pixels); each is moved to the maximum of the quadratic fitted to its 3x3 neighbourhood of the heat
// map before the non-maximum suppression (h x w, row major). A keypoint at the border, or whose neighbourhood is not
// a maximum of a concave quadratic, or whose maximum lies more than one pixel away, keeps its position; the offset
// is clamped to half a pixel. The descriptors are then sampled at the refined positions.
inline void RefineKeypointsSubpixel(const float* heat, int h, int w, Eigen::Matrix<float, 259, Eigen::Dynamic>& features) {
  for (int j = 0; j < features.cols(); ++j) {
    const int x = static_cast<int>(std::lround(features(1, j)));
    const int y = static_cast<int>(std::lround(features(2, j)));
    if (x < 1 || y < 1 || x > w - 2 || y > h - 2) continue;
    auto s = [&](int dx, int dy) { return static_cast<double>(heat[(y + dy) * w + x + dx]); };
    const double c = s(0, 0);
    const double gx = 0.5 * (s(1, 0) - s(-1, 0)), gy = 0.5 * (s(0, 1) - s(0, -1));
    const double hxx = s(1, 0) - 2.0 * c + s(-1, 0), hyy = s(0, 1) - 2.0 * c + s(0, -1);
    const double hxy = 0.25 * (s(1, 1) - s(1, -1) - s(-1, 1) + s(-1, -1));
    const double det = hxx * hyy - hxy * hxy;
    if (hxx >= 0.0 || det <= 0.0) continue;   // not concave
    const double ox = -(hyy * gx - hxy * gy) / det, oy = -(hxx * gy - hxy * gx) / det;
    if (!std::isfinite(ox) || !std::isfinite(oy) || std::abs(ox) > 1.0 || std::abs(oy) > 1.0) continue;
    features(1, j) += static_cast<float>(std::clamp(ox, -0.5, 0.5));
    features(2, j) += static_cast<float>(std::clamp(oy, -0.5, 0.5));
  }
}

#endif  // SUBPIXEL_H_
