---
venue: IROS
year: 2023
repo: sair-lab__AirVO
url: https://github.com/sair-lab/AirVO (now sair-lab/AirSLAM)
commit: 75f39fb (branch airvo_iros, the code that was built and run); master was at d126577
paper: "AirVO: An Illumination-Robust Point-Line Visual Odometry"
languages: C++, Python
ros: ROS 1 Noetic
upstream_docker: "no Dockerfile in the repo; the README points to prebuilt xukuanhit/air_slam images (not used here)"
replication_files: Dockerfile, .dockerignore, docker/run_demo.sh, docker/fetch_umavi.sh, docker/prepare_umavi.py, docker/evaluate_ate.py, docker/airvo_uma.launch
base_image: nvidia/cuda:11.6.2-cudnn8-devel-ubuntu20.04
gpu_required: "yes"
data: downloaded UMA-VI third-floor-csc2 (3.4 GB) and third-floor-csc1 (3.3 GB) from Zenodo 7809282 (CC-BY-4.0)
result: partial
image_size: 13.5 GB
build_minutes: 12
date: "2026-12-21"
---

## Summary

AirVO (branch `airvo_iros`, commit `75f39fb`, source unmodified) builds and runs end to end with
ROS Noetic, OpenCV 4.2, g2o 20230223_git, TensorRT 8.4.3 and CUDA 11.6, which are the versions of
the README. It was evaluated on two of the four UMA-VI sequences of Table II:

| Sequence | Paper | Ours, median | Mean ± SD | Range | Within criterion |
| --- | --- | --- | --- | --- | --- |
| third-floor-csc2 (10 runs) | 0.1312 m | 0.2737 m | 0.261 ± 0.055 m | 0.165-0.346 m | 4/10 |
| third-floor-csc1 (5 runs) | 0.1760 m | 0.1141 m | 0.141 ± 0.098 m | 0.075-0.314 m | 5/5 |

The criterion, fixed before any run, is an ATE RMSE within 2x the paper's value (csc2 <= 0.262 m,
csc1 <= 0.352 m).

**Result: partial.** csc1 is within the criterion in every run and its median is below the paper's
error. csc2, the primary sequence, misses the criterion by its median and in 6 of 10 runs, and no
run reaches the paper's 0.1312 m.

**TensorRT version matters.** With TensorRT 8.6.1 the same code writes an empty trajectory:
the FP16 SuperGlue engine returns only NaN, so there are no stereo matches and the odometry never
initialises. TensorRT 8.4.3 does not have this problem, and neither does an FP32 SuperGlue
engine on 8.6.1 (see "Background: TensorRT 8.6.1").

## Repository

- `airvo_iros` (`75f39fb`, 2024-08-20): AirVO, package `air_vo`: `main.cpp` reads an ASL
  stereo folder, `MapBuilder` runs SuperPoint (TensorRT), SuperGlue (TensorRT, FP16),
  line detection and point-line association, g2o optimisation, and writes the keyframe
  trajectory in TUM format. Launch/config files for OIVIO, UMA-VI, EuRoC, RealSense.
  `run_batch.py` evaluates with `evo_ape tum <gt> <traj> -a`.
- `master` (`d126577` at the time of the test): AirSLAM (T-RO 2025), package `air_slam`. Not built here.
- Weights: `output/superpoint_v1_sim_int32.onnx`, `superglue_indoor_sim_int32.onnx`,
  `superglue_outdoor_sim_int32.onnx` (bundled, no download needed). Nothing was trained.

## Method

1. **Pass criterion**, fixed before any run: AirVO on UMA-VI third-floor-csc2, translational ATE
   RMSE (`evo_ape tum -a`, SE(3) alignment, the call in the authors' `run_batch.py`) within 2x the
   Table II value, i.e. <= 0.262 m (paper: 0.1312 m). For third-floor-csc1: <= 0.352 m (paper 0.1760 m).
2. **Ground-truth frame**, also decided before the first run: UMA-VI's `imu0_trajectory.csv` is the
   IMU pose; AirVO outputs left-camera poses. The primary check converts the ground truth to the cam0
   frame with `T_cam_imu` and the 9.1 ms time shift from the dataset's `camchain-imu-bumblebee.yaml`.
   The unconverted IMU-frame ground truth is reported too, as a secondary number without a verdict.
   The authors' own ground-truth files (the `traj_gt/uma` folder in `run_batch.py`) are not published.
3. **Paper** (arXiv 2212.07595): Table I OIVIO (9 sequences, AirVO 0.0537–0.1009 m), Table II
   UMA-VI (conference-csc1 0.5236, conference-csc2 0.1607, third-floor-csc1 0.1760,
   third-floor-csc2 0.1312 m), Table III ablation.
4. **Data.** UMA-VI is on Zenodo record 7809282 (CC-BY-4.0). A single connection ran at
   40–100 kB/s, so `docker/fetch_umavi.sh` fetches 32 byte ranges in parallel with resume and checks
   `checksum.md5`; both sequences passed. The layout is ASL: cam0/cam1 = Bumblebee2 1024x768 at
   12.5 Hz (986 pairs for csc2), cam2/cam3 = uEye, imu0, and `imu0_trajectory.csv` = pseudo ground
   truth only for the first 10.2 s and last 8.9 s (240 poses, 59.8 s gap), as the paper notes.
   OIVIO could not be downloaded on 2026-12-21: the dataset page says that trajectory downloads are
   temporarily unavailable, and its Google Drive link and the 36 per-sequence links of the archived
   page returned HTTP 404.

## Build notes

- Base image and TensorRT 8.4.3 (`libnvinfer*`, `libnvonnxparsers*`, `libnvinfer-plugin*`) are public:
  Docker Hub and the CUDA apt repository, no NGC account needed. ROS Noetic comes from packages.ros.org.
- `cmake/FindG2O.cmake` requires the g2o app and example libraries (`G2O_CLI_LIBRARY`,
  `G2O_VIEWER_LIBRARY`, `G2O_EXT_FREEGLUT_MINIMAL_LIBRARY`, …), so g2o is built with apps, examples and
  OpenGL/QGLViewer.
- `fatal error: ceres/internal/fixed_array.h`: g2o was built with its vendored Ceres headers, so
  `-DCMAKE_CXX_FLAGS=-DG2O_USE_VENDORED_CERES` is passed to `catkin_make`.
- `fatal error: NvInferPlugin.h`: needs `libnvinfer-plugin-dev`.
- evo needs numpy >= 1.20 (pip is upgraded first), and evo 1.25.2 cannot import with rosbags 0.9.23 or
  0.9.20 (`No module named 'rosbags.serde.serdes'`); rosbags is pinned to 0.9.16.
- The image builds in about 11 minutes plus the base image pull.
- The Dockerfile next to this log copies the checked-out tree of `airvo_iros`. The one used for the
  results below fetched the same commit from GitHub; the build steps are the same.

## Result

TensorRT 8.4.3, unmodified AirVO code (FP16 engines), RTX 3090. The first two csc2 runs gave one PASS
and one FAIL, so the total was then fixed at 10 csc2 and 5 csc1 runs before running the rest. All runs
are listed (ATE RMSE in m, camera-frame ground truth):

- csc2, in order: 0.1653, 0.2932, 0.2860, 0.1793, 0.2823, 0.2495, 0.2961, 0.3462, 0.2650, 0.2504.
- csc1, in order: 0.0825, 0.1209, 0.0749, 0.3135, 0.1141.

Example (two of the csc2 runs):

```
[demo] AirVO processed 986 frames, 231 keyframes in 35 s
[demo] RESULT: FAIL (rmse 0.2650 m, threshold 0.2624 m)
[demo] AirVO processed 986 frames, 237 keyframes in 35 s
[demo] RESULT: PASS (rmse 0.2504 m, threshold 0.2624 m)
```

The first run took 710 s including engine building; later runs took 34-55 s.
`evo_ape tum -a` gives the same value as `docker/evaluate_ate.py` (compared on one trajectory).

## How to reproduce

This is the tested setup (the fork's Dockerfile fetches `airvo_iros` at `75f39fb`):

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/sair-lab__AirVO.git
cd sair-lab__AirVO
docker build --progress=plain -t airvo:demo .
bash docker/fetch_umavi.sh <data> third-floor-csc2      # 3.4 GB from Zenodo, md5-checked
mkdir -p <cache> && chmod 777 <cache>
docker run --rm --gpus all --cpus=3 -v <data>:/data:ro -v <cache>:/cache \
  airvo:demo \
  /opt/airvo/docker/run_demo.sh /data/third-floor-csc2_2019-03-04-20-32-22_IllChange
```

`<data>` and `<cache>` are absolute paths. The first run builds the TensorRT engines into
`<cache>/models`; the GPU needs a few GB of free memory for that. Do not share the cache between
TensorRT versions.

## Limitations

- `run_demo.sh` judges a single run, so on csc2 it can print PASS or FAIL with the same image and data.
- The ATE rests on 11 (csc2) or 12 (csc1) keyframes matched to the start/end ground truth.
- The 15 runs above share one set of TensorRT engines. Later check runs on csc2, not part of the
  result above, used a second, freshly built set: 205-228 keyframes instead of 231-237, and ATE
  0.2663, 0.1774, 0.1593, 0.1491 and 0.2207 m. So the engine build is a second source of variation.
- Not established: why the runs differ, and why csc2 is worse than the paper. The authors'
  ground-truth files, frame convention and number of runs are not published.
- Not run: conference-csc1 and conference-csc2 (Table II), Table III's ablation, OIVIO (Table I, no data).
- No CPU path: SuperPoint/SuperGlue run only through TensorRT.

## Background: TensorRT 8.6.1

The first session used TensorRT 8.6.1.6 with CUDA 11.8 (`nvidia/cuda:11.8.0-cudnn8-devel-ubuntu20.04`)
instead of the versions in the README. The build worked, the ONNX weights converted to engines and
AirVO read all 986 stereo pairs of csc2, but it produced 0 keyframes and an empty trajectory:

```
[demo] AirVO processed 986 frames, 0 keyframes in 198 s
[demo] RESULT: FAIL (no trajectory written)
```

Diagnosis, with prints added to a separate copy of the source:

1. SuperPoint returned 500 keypoints per image, but there were 0 stereo matches, and
   `MapBuilder::Init` needs at least 100 (`src/map_builder.cc:254`).
2. The rectification is not the cause: rectifying 5 pairs with the authors' `uma_bumblebee.yaml` and
   matching ORB features gave 443, 468, 509 and 531 matches that pass AirVO's stereo filter (median
   |dy| 0.00–0.15 px), and 0 on a frame with the lights off (mean intensity 2).
3. The SuperGlue inputs are sane (500 + 500 keypoints, descriptor norm 1), but all 251,001 values of the
   501x501 score matrix are NaN in every frame printed. `decode()` turns the NaNs into 0 matches.
4. FP16 is set unconditionally (`src/super_glue.cpp:132`). Without that line, for SuperGlue only,
   TensorRT 8.6.1 gives 0 NaN, 409 raw / 394 filtered stereo matches on the first printed frame, 240
   keyframes, and a csc2 ATE of 0.2183 m (one run).
5. TensorRT 8.4.3 with the unmodified FP16 code: 0 NaN, 412 raw / 396 filtered stereo matches on the first
   printed frame. This is the version in the Dockerfile and in the results above.

## Reviewer note

Checked: the run logs hold the listed values; the medians (0.274 m over 10 csc2 runs, 0.114 m over 5
csc1 runs) and the 4/10 and 5/5 counts recompute from them. Table II of the paper gives AirVO 0.1312 m
(third-floor-csc2) and 0.1760 m (third-floor-csc1). The TensorRT 8.6.1 debug log shows 251001 of 251001
SuperGlue outputs as NaN, the 8.4.3 log 412 stereo matches on the first frame, and `src/super_glue.cpp`
sets `BuilderFlag::kFP16` unconditionally at commit 75f39fb.
