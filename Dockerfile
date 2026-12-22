# AirVO (IROS 2023): illumination-robust stereo point-line visual odometry.
#
# The master branch of this repository now holds AirSLAM (T-RO 2025). The code
# of the IROS 2023 paper lives on the branch `airvo_iros`; this Dockerfile
# belongs to that branch and builds the checked-out tree. SuperPoint and
# SuperGlue run with NVIDIA TensorRT 8.4.3 and CUDA 11.6, the versions in this
# branch's README (from the public CUDA apt repository, no NGC account
# needed), on the authors' released ONNX weights, so a GPU is required. Do not
# move to TensorRT 8.6: there the FP16 SuperGlue engine returns only NaN
# scores, so no stereo match is found and VO never initialises.
#
# Build (at most 3 parallel jobs):
#   docker build --progress=plain -t airvo:demo .
#
# Demo: AirVO on a UMA-VI sequence with illumination changes (CC-BY-4.0,
# https://zenodo.org/record/7809282), translational ATE (RMSE, SE(3) alignment,
# same as the authors' `evo_ape tum -a`) against the dataset's ground truth:
#   docker/fetch_umavi.sh <data> third-floor-csc2
#   mkdir -p <cache> && chmod 777 <cache>    # the container runs as uid 1000
#   docker run --rm --gpus all --cpus=3 -v <data>:/data:ro \
#     -v <cache>:/cache airvo:demo \
#     /opt/airvo/docker/run_demo.sh /data/third-floor-csc2_2019-03-04-20-32-22_IllChange
# The optional /cache volume keeps the TensorRT engines (built on the first run,
# 10+ minutes) between runs; do not share it between TensorRT versions. Results
# vary from run to run, so repeat the demo before judging a single ATE. The demo
# ends with `[demo] RESULT: PASS|FAIL`.
FROM nvidia/cuda:11.6.2-cudnn8-devel-ubuntu20.04

ARG DEBIAN_FRONTEND=noninteractive
ARG G2O_TAG=20230223_git
ENV MAKEFLAGS=-j3

# ROS Noetic from packages.ros.org (current signing key), TensorRT 8.4.3 from the
# CUDA apt repository already configured in the base image.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl gnupg git cmake build-essential \
        libeigen3-dev libopencv-dev libyaml-cpp-dev libboost-all-dev \
        libgoogle-glog-dev libgflags-dev libsuitesparse-dev \
        python3-pip python3-numpy unzip \
    && curl -fsSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
       -o /usr/share/keyrings/ros-archive-keyring.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros/ubuntu focal main" \
       > /etc/apt/sources.list.d/ros1-latest.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        ros-noetic-ros-base ros-noetic-cv-bridge ros-noetic-image-transport \
        ros-noetic-roslaunch \
        libnvinfer8=8.4.3-1+cuda11.6 libnvinfer-dev=8.4.3-1+cuda11.6 \
        libnvonnxparsers8=8.4.3-1+cuda11.6 libnvonnxparsers-dev=8.4.3-1+cuda11.6 \
    && rm -rf /var/lib/apt/lists/*

# g2o at the tag listed in the README. AirVO's cmake/FindG2O.cmake
# requires the app and example libraries too (cli, viewer, simulator, parser,
# interface, interactive, incremental, ext_freeglut_minimal, opengl_helper), so g2o
# is built with apps, examples and OpenGL/QGLViewer support.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1-mesa-dev libglu1-mesa-dev freeglut3-dev qtbase5-dev libqglviewer-dev-qt5 \
    && rm -rf /var/lib/apt/lists/* \
    && git clone --depth 1 -b ${G2O_TAG} https://github.com/RainerKuemmerle/g2o.git /tmp/g2o \
    && cmake -S /tmp/g2o -B /tmp/g2o/build -DCMAKE_BUILD_TYPE=Release \
        -DG2O_BUILD_APPS=ON -DG2O_BUILD_EXAMPLES=ON -DG2O_USE_OPENGL=ON \
    && cmake --build /tmp/g2o/build -j3 && cmake --install /tmp/g2o/build \
    && rm -rf /tmp/g2o && ldconfig

# evo is the evaluator the authors call in run_batch.py (evo_ape tum ... -a).
# (pip itself is upgraded first: Ubuntu 20.04's pip 20.0 leaves the apt numpy 1.17 in place.)
# rosbags is pinned: newer versions dropped rosbags.serde.serdes, which evo 1.25.2 imports.
RUN python3 -m pip install --no-cache-dir --upgrade "pip<25" \
    && python3 -m pip install --no-cache-dir "evo==1.25.2" "rosbags==0.9.16" "numpy>=1.20,<1.25"

# TensorRT plugin headers (NvInferPlugin.h, included by Thirdparty/TensorRTBuffer).
RUN apt-get update && apt-get install -y --no-install-recommends \
        libnvinfer-plugin8=8.4.3-1+cuda11.6 libnvinfer-plugin-dev=8.4.3-1+cuda11.6 \
    && rm -rf /var/lib/apt/lists/*

# AirVO (this branch) in a catkin workspace.
# g2o was built with its vendored Ceres headers; FindG2O.cmake does not export that
# definition, so it is passed explicitly (otherwise <ceres/internal/fixed_array.h> is missing).
COPY . /opt/catkin_ws/src/air_vo
RUN /bin/bash -c "source /opt/ros/noetic/setup.bash && cd /opt/catkin_ws && catkin_make -j3 -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=-DG2O_USE_VENDORED_CERES"

COPY docker /opt/airvo/docker
RUN chmod +x /opt/airvo/docker/*.sh \
    && useradd -m -u 1000 airvo \
    && mkdir -p /cache && chown airvo:airvo /cache

ENV ROSCONSOLE_STDOUT_LINE_BUFFERED=1 \
    AIRVO_CACHE=/cache
USER airvo
WORKDIR /home/airvo
CMD ["/opt/airvo/docker/run_demo.sh"]
