#ifndef FEATURE_DECODING_H_
#define FEATURE_DECODING_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <vector>

#include <Eigen/Core>
#include <opencv2/opencv.hpp>

// CPU side of the point networks (SuperPoint, PLNet): network input and decoding of heat map and descriptor map.

// gray image to floats in [0, 1], row major
inline void ImageToFloat(const cv::Mat& image, float* data) {
  static const std::array<float, 256> table = [] {
    std::array<float, 256> t;
    for (int i = 0; i < 256; ++i) t[i] = float(i) / 255.0;
    return t;
  }();
  for (int row = 0; row < image.rows; ++row) {
    const uchar* ptr = image.ptr(row);
    float* out = data + static_cast<size_t>(row) * image.cols;
    for (int col = 0; col < image.cols; ++col) out[col] = table[ptr[col]];
  }
}

// keypoints (rows 0-2: score, x, y) with a score of at least threshold, the top_k best ones if there are more
inline void DetectKeypoints(const float* heat_map, Eigen::Matrix<float, 259, Eigen::Dynamic>& features, int h, int w,
    float threshold, int border, int top_k) {
  std::vector<float> scores, xs, ys;
  scores.reserve(4 * top_k);
  xs.reserve(4 * top_k);
  ys.reserve(4 * top_k);

  const int min_x = std::max(border, 0), max_x = std::min(w - border, w - 1);
  const int min_y = std::max(border, 0), max_y = std::min(h - border, h - 1);
  for (int y = min_y; y <= max_y; ++y) {
    const float* row = heat_map + static_cast<size_t>(y) * w;
    for (int x = min_x; x <= max_x; ++x) {
      if (row[x] < threshold) continue;
      scores.push_back(row[x]);
      xs.push_back(float(x));
      ys.push_back(float(y));
    }
  }

  std::vector<size_t> indexes(scores.size());
  std::iota(indexes.begin(), indexes.end(), 0);
  if (static_cast<int>(scores.size()) > top_k) {
    std::sort(indexes.begin(), indexes.end(), [&scores](size_t i1, size_t i2) { return scores[i1] > scores[i2]; });
    indexes.resize(top_k);
  }
  features.resize(259, indexes.size());
  for (size_t i = 0; i < indexes.size(); ++i) {
    features(0, i) = scores[indexes[i]];
    features(1, i) = xs[indexes[i]];
    features(2, i) = ys[indexes[i]];
  }
}

// rows 3-258: descriptors at the keypoints, bilinear interpolation of the 256 x h x w map (cell size s), normalized
inline void SampleDescriptors(const float* descriptors, Eigen::Matrix<float, 259, Eigen::Dynamic>& features, int h, int w,
    int s) {
  const int num = features.cols();
  const float sx = 2.f / (w * s - s / 2 - 0.5);
  const float bx = (1 - s) / (w * s - s / 2 - 0.5) - 1;
  const float sy = 2.f / (h * s - s / 2 - 0.5);
  const float by = (1 - s) / (h * s - s / 2 - 0.5) - 1;

  Eigen::Array<float, 1, Eigen::Dynamic> kpts_x_norm = features.block(1, 0, 1, num).array() * sx + bx;
  Eigen::Array<float, 1, Eigen::Dynamic> kpts_y_norm = features.block(2, 0, 1, num).array() * sy + by;
  kpts_x_norm = (kpts_x_norm + 1) * 0.5;
  kpts_y_norm = (kpts_y_norm + 1) * 0.5;

  auto clip = [](int val, int max) { return val < 0 ? 0 : std::min(val, max - 1); };
  struct Sample { int nw, ne, sw, se; float w_nw, w_ne, w_sw, w_se; };
  std::vector<Sample> samples(num);
  for (int j = 0; j < num; ++j) {
    const float ix = kpts_x_norm(0, j) * (w - 1);
    const float iy = kpts_y_norm(0, j) * (h - 1);
    const int x0 = clip(std::floor(ix), w), y0 = clip(std::floor(iy), h);
    const int x1 = clip(x0 + 1, w), y1 = clip(y0 + 1, h);
    samples[j] = {y0 * w + x0, y0 * w + x1, y1 * w + x0, y1 * w + x1,
        (x1 - ix) * (y1 - iy), (ix - x0) * (y1 - iy), (x1 - ix) * (iy - y0), (ix - x0) * (iy - y0)};
  }

  // channel by channel: one channel of the map fits into the cache
  Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic> sampled(num, 256);
  for (int i = 0; i < 256; ++i) {
    const float* map = descriptors + static_cast<size_t>(i) * h * w;
    float* out = sampled.data() + static_cast<size_t>(i) * num;
    for (int j = 0; j < num; ++j) {
      const Sample& p = samples[j];
      out[j] = map[p.nw] * p.w_nw + map[p.ne] * p.w_ne + map[p.sw] * p.w_sw + map[p.se] * p.w_se;
    }
  }
  Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic> descriptor_matrix = sampled.transpose();
  descriptor_matrix.colwise().normalize();
  features.bottomRows(256) = descriptor_matrix;
}

#endif  // FEATURE_DECODING_H_
