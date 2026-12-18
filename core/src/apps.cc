#include "apps.h"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <thread>
#include <vector>
#include <sys/stat.h>
#include <opencv2/opencv.hpp>
#include <Eigen/Core>

#include "dataset.h"
#include "map.h"
#include "map_builder.h"
#include "map_refiner.h"
#include "map_user.h"
#include "utils.h"

namespace {

// creates the directory and its parents
bool MakeDirs(const std::string& path){
  for(size_t pos = path.find('/', 1); pos != std::string::npos; pos = path.find('/', pos + 1)){
    mkdir(path.substr(0, pos).c_str(), 0775);
  }
  mkdir(path.c_str(), 0775);
  return PathExists(path);
}

bool CheckFile(const std::string& path, const std::string& name){
  if(FileExists(path)) return true;
  std::cerr << name << " " << path << " doesn't exist" << std::endl;
  return false;
}

}  // namespace

int RunVisualOdometryApp(VisualOdometryConfigs& configs, PublisherPtr publisher, const KeepRunning& keep_running){
  MapBuilder map_builder(configs, publisher);
  std::cout << "map_builder done" << std::endl;

  Dataset dataset(configs.dataroot, map_builder.UseIMU());
  size_t dataset_length = dataset.GetDatasetLength();
  std::cout << "dataset done" << std::endl;

  double sum_time = 0;
  int image_num = 0;
  for(size_t i = 0; i < dataset_length && keep_running(); ++i){
    std::cout << "i ====== " << i << std::endl;
    cv::Mat image_left, image_right;
    double timestamp;
    ImuDataList batch_imu_data;
    if(!dataset.GetData(i, image_left, image_right, batch_imu_data, timestamp)) continue;

    InputDataPtr data = std::shared_ptr<InputData>(new InputData());
    data->index = i;
    data->time = timestamp;
    data->image_left = image_left;
    data->image_right = image_right;
    data->batch_imu_data = batch_imu_data;

    auto before_infer = std::chrono::high_resolution_clock::now();   
    map_builder.AddInput(data);
    auto after_infer = std::chrono::high_resolution_clock::now();
    auto cost_time = std::chrono::duration_cast<std::chrono::milliseconds>(after_infer - before_infer).count();
    sum_time += (double)cost_time;
    image_num++;
    std::cout << "One Frame Processing Time: " << cost_time << " ms." << std::endl;
  }
  std::cout << "Average FPS = " << image_num / (sum_time / 1000.0) << std::endl;

  return FinishMapping(map_builder, configs.saving_dir);
}

int FinishMapping(MapBuilder& map_builder, const std::string& saving_dir){
  std::cout << "Waiting to stop..." << std::endl; 
  map_builder.Stop();
  while(!map_builder.IsStopped()){
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  std::cout << "Map building has been stopped" << std::endl; 

  if(saving_dir.empty()){
    std::cout << "saving_dir is not set, the map is not saved" << std::endl;
    return 0;
  }
  if(!MakeDirs(saving_dir)){
    std::cerr << "cannot create saving_dir " << saving_dir << std::endl;
    return 1;
  }
  map_builder.SaveTrajectory(ConcatenateFolderAndFileName(saving_dir, "trajectory_v0.txt"));
  map_builder.SaveStageTimes(ConcatenateFolderAndFileName(saving_dir, "stage_times.txt"));
  map_builder.SaveMap(saving_dir);
  return 0;
}

int RunMapRefinementApp(MapRefinementConfigs& configs, const MapRefinementAppOptions& options, PublisherPtr publisher){
  const std::string& map_root = options.map_root;
  if(!CheckFile(ConcatenateFolderAndFileName(map_root, "AirSLAM_mapv0.bin"), "map") ||
      !CheckFile(options.voc_path, "vocabulary")){
    return 1;
  }

  MapRefiner map_refiner(configs, publisher);

  std::cout << "Loading map and vocabulary..." << std::endl;
  map_refiner.LoadMap(map_root);
  map_refiner.LoadVocabulary(options.voc_path);
  std::cout << "Done." << std::endl;

  map_refiner.Wait(options.breakpoint);

  std::cout << "Building covisibility graph..." << std::endl;
  map_refiner.UpdateCovisibilityGraph();
  std::cout << "Done." << std::endl;

  std::cout << "Loop detection..." << std::endl;
  int loop_num = map_refiner.LoopDetection();
  std::cout << "Done, " << loop_num << " loop pairs are found." << std::endl;

  std::cout << "Optimizing pose graph..." << std::endl;
  map_refiner.PoseGraphRefinement();
  std::cout << "Done." << std::endl;

  map_refiner.Wait(options.breakpoint);

  std::cout << "Merging mappoints..." << std::endl;
  map_refiner.MergeMap();
  std::cout << "Done." << std::endl;

  map_refiner.Wait(options.breakpoint);

  std::cout << "Optimizing global map..." << std::endl;
  map_refiner.GlobalMapOptimization();
  map_refiner.UpdateCovisibilityGraph();
  std::cout << "Done." << std::endl;

  std::cout << "Build junction database..." << std::endl;
  map_refiner.BuildJunctionDatabase();
  std::cout << "Done." << std::endl;

  map_refiner.SaveTrajectory(ConcatenateFolderAndFileName(map_root, "trajectory_v1.txt"));

  map_refiner.Wait(options.breakpoint);

  std::cout << "Saving final map..." << std::endl;
  map_refiner.SaveFinalMap(map_root);
  std::cout << "Done." << std::endl;

  map_refiner.StopVisualization();
  return 0;
}

int RunRelocalizationApp(RelocalizationConfigs& configs, const RelocalizationAppOptions& options,
    PublisherPtr publisher, const KeepRunning& keep_running){
  if(!CheckFile(ConcatenateFolderAndFileName(options.map_root, "AirSLAM_mapv1.bin"), "map") ||
      !CheckFile(options.voc_path, "vocabulary")){
    return 1;
  }
  if(!PathExists(configs.dataroot)){
    std::cerr << "dataroot " << configs.dataroot << " doesn't exist" << std::endl;
    return 1;
  }

  MapUser map_user(configs, publisher);
  map_user.LoadMap(options.map_root);
  map_user.LoadVocabulary(options.voc_path);

  std::vector<std::string> image_names;
  GetFileNames(configs.dataroot, image_names);
  std::sort(image_names.begin(), image_names.end());
  // the folder may hold other files too
  image_names.erase(std::remove_if(image_names.begin(), image_names.end(), [&](const std::string& name){
    return !cv::haveImageReader(ConcatenateFolderAndFileName(configs.dataroot, name));
  }), image_names.end());
  size_t dataset_length = image_names.size();
  if(dataset_length == 0){
    std::cerr << "There are no images in " << configs.dataroot << std::endl;
    return 1;
  }

  std::vector<std::pair<std::string, Eigen::Matrix4d>> trajectory;
  Eigen::Matrix4d base_frame_pose = map_user.GetBaseFramePose();
  double base_frame_time = map_user.GetBaseFrameTimestamp();
  trajectory.emplace_back(std::make_pair(("base "+DoubleTimeToString(base_frame_time)), base_frame_pose));

  int success_num = 0;
  for(size_t i = 0; i < dataset_length && keep_running(); ++i){
    std::cout << "i ====== " << i << std::endl;

    cv::Mat image = cv::imread(ConcatenateFolderAndFileName(configs.dataroot, image_names[i]), 0);
    Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
    size_t pos = image_names[i].find_last_of('.');
    std::string image_idx = "fail " + image_names[i].substr(0, pos);

    auto before_infer = std::chrono::high_resolution_clock::now();
    if(map_user.Relocalization(image, pose)){
      image_idx = "success " + image_names[i].substr(0, pos);
      success_num++;
    }
    auto after_infer = std::chrono::high_resolution_clock::now();
    auto cost_time = std::chrono::duration_cast<std::chrono::milliseconds>(after_infer - before_infer).count();
    std::cout << "One Frame Processing Time: " << cost_time << " ms." << std::endl;

    trajectory.emplace_back(std::make_pair(image_idx, pose));
  }

  SaveTumTrajectoryToFile(options.traj_path, trajectory);
  std::cout << "sum_num = " << dataset_length << ", success_num = " << success_num << ", recall = " << (float)success_num / dataset_length << std::endl;

  map_user.StopVisualization();
  return 0;
}
