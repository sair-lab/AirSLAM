#ifndef APPS_H_
#define APPS_H_

#include <functional>
#include <string>

#include "publisher.h"
#include "read_configs.h"

// The programs of AirSLAM without ROS: the nodes of the ROS 1 and ROS 2 packages read their parameters and call these
// functions. They return the exit code of the program. keep_running() == false stops them early.

struct MapRefinementAppOptions{
  std::string map_root;   // directory of AirSLAM_mapv0.bin, the results are saved there
  std::string voc_path;
  int breakpoint = 0;     // 1: wait for the key c after every step
};

struct RelocalizationAppOptions{
  std::string map_root;   // directory of AirSLAM_mapv1.bin
  std::string voc_path;
  std::string traj_path;  // output file
};

typedef std::function<bool()> KeepRunning;

class MapBuilder;

// mapping with the dataset configs.dataroot
int RunVisualOdometryApp(VisualOdometryConfigs& configs, PublisherPtr publisher, const KeepRunning& keep_running);

// processes the data in the buffers and saves the trajectory and the map in saving_dir (empty: nothing is saved)
int FinishMapping(MapBuilder& map_builder, const std::string& saving_dir);

int RunMapRefinementApp(MapRefinementConfigs& configs, const MapRefinementAppOptions& options, PublisherPtr publisher);

// relocalization of the images in the folder configs.dataroot
int RunRelocalizationApp(RelocalizationConfigs& configs, const RelocalizationAppOptions& options,
    PublisherPtr publisher, const KeepRunning& keep_running);

#endif  // APPS_H_
