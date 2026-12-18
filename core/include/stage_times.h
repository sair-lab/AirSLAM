#ifndef STAGE_TIMES_H_
#define STAGE_TIMES_H_

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <map>
#include <mutex>
#include <string>
#include <vector>

// Wall-clock duration (ms) of each pipeline stage, summarised per stage (count, mean, p50, p95, max, total) by Save().
// Recording costs a mutex and a push_back (about a microsecond), so it is always on.
class StageTimes {
 public:
  using Clock = std::chrono::steady_clock;

  void Add(const std::string& stage, double ms) {
    std::lock_guard<std::mutex> lock(_mutex);
    _times[stage].push_back(ms);
  }

  // Adds the time elapsed since `start` under `stage` and returns now, so consecutive stages can be chained:
  //   auto t = StageTimes::Clock::now(); A(); t = GlobalStageTimes().Lap("a", t); B(); t = GlobalStageTimes().Lap("b", t);
  Clock::time_point Lap(const std::string& stage, Clock::time_point start) {
    const Clock::time_point now = Clock::now();
    Add(stage, std::chrono::duration<double, std::milli>(now - start).count());
    return now;
  }

  // Counts an event (e.g. a frame that lost tracking); Save() lists the counts after the stage table.
  void Count(const std::string& name, long n = 1) {
    std::lock_guard<std::mutex> lock(_mutex);
    _counts[name] += n;
  }

  void Save(const std::string& path) const {
    std::lock_guard<std::mutex> lock(_mutex);
    std::ofstream out(path);
    out << std::fixed << std::setprecision(3) << "stage n mean_ms p50_ms p95_ms max_ms total_s\n";
    for (auto kv : _times) {
      std::vector<double>& v = kv.second;
      if (v.empty()) continue;
      std::sort(v.begin(), v.end());
      double sum = 0.0;
      for (double x : v) sum += x;
      auto q = [&v](double p) { return v[std::min(v.size() - 1, static_cast<size_t>(p * v.size()))]; };
      out << kv.first << ' ' << v.size() << ' ' << sum / v.size() << ' ' << q(0.5) << ' ' << q(0.95) << ' '
          << v.back() << ' ' << sum / 1e3 << '\n';
    }
    if (!_counts.empty()) out << "count n\n";
    for (const auto& kv : _counts) out << kv.first << ' ' << kv.second << '\n';
  }

  void Clear() {
    std::lock_guard<std::mutex> lock(_mutex);
    _times.clear();
    _counts.clear();
  }

 private:
  mutable std::mutex _mutex;
  std::map<std::string, std::vector<double>> _times;
  std::map<std::string, long> _counts;
};

// Process-wide instance used by all modules (feature detection, matching, tracking, local mapping).
inline StageTimes& GlobalStageTimes() {
  static StageTimes stage_times;
  return stage_times;
}

// Records the lifetime of the object under `stage`.
class ScopedStage {
 public:
  explicit ScopedStage(const char* stage) : _stage(stage), _start(StageTimes::Clock::now()) {}
  ~ScopedStage() { GlobalStageTimes().Lap(_stage, _start); }
  ScopedStage(const ScopedStage&) = delete;
  ScopedStage& operator=(const ScopedStage&) = delete;

 private:
  const char* _stage;
  StageTimes::Clock::time_point _start;
};

#endif  // STAGE_TIMES_H_
