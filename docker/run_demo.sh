#!/usr/bin/env bash
# Headless AirVO demo on one UMA-VI sequence (see the Dockerfile header).
# Usage: run_demo.sh <sequence_dir> [max_rmse_m]
#   <sequence_dir>: an unpacked UMA-VI sequence (docker/fetch_umavi.sh)
#   max_rmse_m:     pass threshold on the translational ATE RMSE; the default is
#                   2x the paper's Table II value for the known sequences.
# Outputs go to $AIRVO_OUT (default: a new temporary directory).
set -euo pipefail

SEQ_DIR=${1:-}
if [ -z "${SEQ_DIR}" ] || [ ! -d "${SEQ_DIR}" ]; then
  echo "usage: run_demo.sh <UMA-VI sequence dir> [max_rmse_m]" >&2
  echo "[demo] RESULT: FAIL (no sequence directory given)"
  exit 2
fi
SEQ_NAME=$(basename "${SEQ_DIR}")

# Paper, Table II (AirVO, translational RMSE in m).
case "${SEQ_NAME}" in
  conference-csc1*)  PAPER=0.5236 ;;
  conference-csc2*)  PAPER=0.1607 ;;
  third-floor-csc1*) PAPER=0.1760 ;;
  third-floor-csc2*) PAPER=0.1312 ;;
  *) PAPER="" ;;
esac
if [ -n "${2:-}" ]; then
  MAX_RMSE=$2
elif [ -n "${PAPER}" ]; then
  MAX_RMSE=$(python3 -c "print(2 * ${PAPER})")
else
  MAX_RMSE=0.5
fi

OUT=${AIRVO_OUT:-$(mktemp -d)}
CACHE=${AIRVO_CACHE:-${OUT}}
MODEL_DIR="${CACHE}/models"
mkdir -p "${OUT}" "${MODEL_DIR}"
# roslaunch logs go to the output directory (works for any --user).
export ROS_HOME="${OUT}/ros_home"
mkdir -p "${ROS_HOME}/log"
# The ONNX weights are the authors' (output/ of the airvo_iros branch); TensorRT
# engines are built next to them on the first run and reused afterwards.
for f in /opt/catkin_ws/src/air_vo/output/*.onnx; do
  [ -e "${MODEL_DIR}/$(basename "${f}")" ] || cp "${f}" "${MODEL_DIR}/"
done

# ROS setup scripts read unset variables, so -u is relaxed while sourcing.
set +u
# shellcheck disable=SC1091
source /opt/catkin_ws/devel/setup.bash
set -u
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || true

echo "[demo] sequence ${SEQ_NAME}, output ${OUT}"
python3 /opt/airvo/docker/prepare_umavi.py "${SEQ_DIR}" "${OUT}"

START=$(date +%s)
roslaunch /opt/airvo/docker/airvo_uma.launch \
  dataroot:="${OUT}/airvo_input" model_dir:="${MODEL_DIR}" \
  saving_dir:="${OUT}" traj_path:="${OUT}/traj.txt" > "${OUT}/airvo.log" 2>&1 || true
END=$(date +%s)
NFRAMES=$(grep -c "^i ===== " "${OUT}/airvo.log" || true)
NKF=$(grep -o "_keyframe_ids.size = [0-9]*" "${OUT}/airvo.log" | awk '{print $3}' || true)
grep -E "Save file|_keyframe_ids|ERROR|Error|error" "${OUT}/airvo.log" | tail -n 5 || true
echo "[demo] AirVO processed ${NFRAMES} frames, ${NKF:-0} keyframes in $((END - START)) s"

if [ ! -s "${OUT}/traj.txt" ]; then
  echo "[demo] RESULT: FAIL (no trajectory written; see ${OUT}/airvo.log)"
  exit 1
fi

echo "[demo] secondary check: ground truth left in the IMU frame (no extrinsic applied)"
python3 /opt/airvo/docker/evaluate_ate.py "${OUT}/gt_imu_tum.txt" "${OUT}/traj.txt" \
  --max-rmse "${MAX_RMSE}" --name "${SEQ_NAME} (IMU-frame GT)" --max-diff 0.02 --report-only || true
echo "[demo] primary check: ground truth in the left-camera frame"
python3 /opt/airvo/docker/evaluate_ate.py "${OUT}/gt_tum.txt" "${OUT}/traj.txt" \
  --max-rmse "${MAX_RMSE}" --paper "${PAPER:-nan}" --name "${SEQ_NAME}"
