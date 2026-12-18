#ifndef MAP_REFINER_H_
#define MAP_REFINER_H_

#include <atomic>
#include <thread>
#include <iostream>
#include <chrono>
#include <opencv2/opencv.hpp>
#include <Eigen/Core>

#include "super_point.h"
#include "super_glue.h"
#include "read_configs.h"
#include "imu.h"
#include "dataset.h"
#include "camera.h"
#include "frame.h"
#include "point_matcher.h"
#include "line_processor.h"
#include "map.h"
#include "publisher.h"
#include "g2o_optimization/types.h"
#include "g2o_optimization/loop_geometry.h"
#include "bow/database.h"

struct LoopGroupCandidate{
  LoopGroupCandidate(): group_score(0) {}

  std::set<FramePtr> group_frames;
  double group_score;
};

struct LoopFramePair{
  LoopFramePair() {}

  FramePtr query_frame;
  FramePtr loop_frame;
  RelativePose Tlq;                                  // pose of the query frame in the loop frame
  int num_supports = 0;                              // loops close to this one that agree with it
  std::vector<std::pair<int, MappointPtr>> matches;  // keypoint of the query frame, map point of the loop frames
};


class MapRefiner{
public:
  MapRefiner();
  MapRefiner(MapRefinementConfigs& configs, PublisherPtr publisher);
  ~MapRefiner();

  void LoadMap(const std::string& map_root);

  // for loop closure
  void LoadVocabulary(const std::string voc_path);

  void UpdateCovisibilityGraph();

  int LoopDetection();
  void LoopDetection(FramePtr frame, DBoW2::WordIdToFeatures& word_features, DBoW2::BowVector& bow_vector);
  // pose of the query frame from its matches with the map points of the loop frame
  bool EstimateLoopPose(FramePtr frame, FramePtr loop_frame, const std::vector<cv::DMatch>& loop_matches, int min_inliers, 
      LoopFramePair& loop_frame_pair, std::vector<MappointPtr>& matched_mappoints, std::vector<bool>& outlier_mappoints);
  void RelativatePoseEstimation(FramePtr frame, DBoW2::WordIdToFeatures& word_features, 
      FramePtr loop_frame, std::vector<cv::DMatch>& loop_matches, std::map<FramePtr, LoopGroupCandidate>& group_candidates);

  RelativePose OdometryBetween(FramePtr f1, FramePtr f2, double& length);
  // false: too far from each other to be compared
  bool CompareLoops(const LoopFramePair& loop1, const LoopFramePair& loop2, bool& consistent);
  bool ConfirmLoop(const LoopFramePair& loop);
  // removes the loops that contradict the odometry or the other loops of the same place
  void SelectConsistentLoops();
  void PoseGraphRefinement();

  void MergeMap();
  void MergeMappoints();
  void MergeMappointGroup(const std::set<int>& mappoint_group);
  void MergeMaplines();
  void MergeMaplineGroup(const std::set<int>& mapline_group);

  void GlobalMapOptimization();

  // for junction database
  void BuildJunctionDatabase();

  // for saving
  void SaveTrajectory(std::string save_path);
  void SaveFinalMap(std::string map_root);

  // for visualization
  void PubMap();
  void StopVisualization();
  void Wait(int breakpoint);

private:
  // tmp
  double odometry_length;
  std::map<int, std::pair<double, double>> travelled;   // keyframe id -> length (m) and rotation (rad) of the trajectory
  std::vector<LoopFramePair> loop_frame_pairs;
  std::map<MappointPtr, std::set<MappointPtr>> merged_mappoints;
  bool merging_failed = false;   // the global optimization after the merging was rejected


private:
  // class
  MapRefinementConfigs _configs;
  PointMatcherPtr _point_matcher;
  MapPtr _map;
  CameraPtr _camera;

  // for loop closure
  DatabasePtr _database;

  // for visualization
  PublisherPtr _publisher;
  std::mutex _map_mutex;
  std::atomic<bool> _stop{false};
  bool _map_ready;
  std::thread _visualization_thread;
};

#endif  // MAP_REFINER_H_