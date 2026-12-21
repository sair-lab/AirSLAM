#!/usr/bin/env bash
# Download and unpack one UMA-VI sequence (CC-BY-4.0, https://zenodo.org/record/7809282).
# Zenodo serves each connection slowly, so the file is fetched in parallel byte
# ranges (resumable) and checked against the record's checksum.md5.
#
# Usage: docker/fetch_umavi.sh <data_dir> [sequence] [connections]
#   sequence: third-floor-csc2 (default), third-floor-csc1, conference-csc1, conference-csc2
set -euo pipefail

DATA_DIR=${1:?usage: fetch_umavi.sh <data_dir> [sequence] [connections]}
SEQ=${2:-third-floor-csc2}
NCONN=${3:-32}

case "${SEQ}" in
  third-floor-csc1) NAME=third-floor-csc1_2019-03-04-20-06-37_IllChange ;;
  third-floor-csc2) NAME=third-floor-csc2_2019-03-04-20-32-22_IllChange ;;
  conference-csc1)  NAME=conference-csc1_2019-03-07-14-03-51_IllChange ;;
  conference-csc2)  NAME=conference-csc2_2019-03-07-14-22-12_IllChange ;;
  *) echo "unknown sequence ${SEQ}" >&2; exit 2 ;;
esac

BASE=https://zenodo.org/api/records/7809282/files
URL="${BASE}/${NAME}.zip/content"
mkdir -p "${DATA_DIR}"
cd "${DATA_DIR}"

if [ -d "${NAME}" ]; then
  echo "[fetch] ${DATA_DIR}/${NAME} already exists"
  exit 0
fi

curl -fsSL -o checksum.md5 "${BASE}/checksum.md5/content"
SIZE=$(curl -fsSLI "${URL}" | tr -d '\r' | awk 'tolower($1)=="content-length:"{v=$2} END{print v}')
echo "[fetch] ${NAME}.zip: ${SIZE} bytes in ${NCONN} parallel ranges"

PARTS="${NAME}.parts"
mkdir -p "${PARTS}"
CHUNK=$(( (SIZE + NCONN - 1) / NCONN ))

fetch_part() {
  local k=$1 start end want have
  start=$(( k * CHUNK ))
  end=$(( start + CHUNK - 1 ))
  [ "${end}" -ge "${SIZE}" ] && end=$(( SIZE - 1 ))
  want=$(( end - start + 1 ))
  for _ in $(seq 1 200); do
    have=$(stat -c %s "${PARTS}/${k}" 2>/dev/null || echo 0)
    [ "${have}" -ge "${want}" ] && return 0
    curl -fsSL --max-time 600 -r "$(( start + have ))-${end}" "${URL}" >> "${PARTS}/${k}" || true
  done
  echo "[fetch] part ${k} incomplete" >&2
  return 1
}
export -f fetch_part
export URL SIZE CHUNK PARTS

seq 0 $(( NCONN - 1 )) | xargs -P "${NCONN}" -I{} bash -c 'fetch_part {}'

: > "${NAME}.zip"
for k in $(seq 0 $(( NCONN - 1 ))); do cat "${PARTS}/${k}" >> "${NAME}.zip"; done
rm -rf "${PARTS}"

EXPECTED=$(grep "${NAME}.zip" checksum.md5 | awk '{print $1}')
ACTUAL=$(md5sum "${NAME}.zip" | awk '{print $1}')
if [ -n "${EXPECTED}" ] && [ "${EXPECTED}" != "${ACTUAL}" ]; then
  echo "[fetch] md5 mismatch: ${ACTUAL} != ${EXPECTED}" >&2
  exit 1
fi
echo "[fetch] md5 OK (${ACTUAL})"
unzip -q "${NAME}.zip"
rm -f "${NAME}.zip"
echo "[fetch] unpacked to ${DATA_DIR}/${NAME}"
