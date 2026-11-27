#!/usr/bin/env bash
# Downloads the YOLOX models and builds the 1080p30 test video.
# Runs on the host (needs curl and ffmpeg with libx264).
# Usage: prepare_data.sh [DATA_DIR]   (default: <repo>/mediapipe/models)
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../../../.." && pwd)
DATA=${1:-$REPO/mediapipe/models}
VIDEO_URL=https://storage.openvinotoolkit.org/repositories/openvino_notebooks/data/data/video/people.mp4

for name in yolox_s yolox_x; do
  dir="$DATA/${name}-int8-ov"
  mkdir -p "$dir"
  for ext in xml bin; do
    file="$dir/$name.$ext"
    [[ -s "$file" ]] && continue
    curl -fL --retry 3 -o "$file" \
      "https://huggingface.co/OpenVINO/${name}-int8-ov/resolve/main/$name.$ext"
  done
done

mkdir -p "$DATA/video"
src="$DATA/video/people_src.mp4"
out="$DATA/video/people_1080p30_6M.mp4"
[[ -s "$src" ]] || curl -fL --retry 3 -o "$src" "$VIDEO_URL"
if [[ ! -s "$out" ]]; then
  # Looped to ~120 s; GOP 60 and no B-frames, like a typical camera stream.
  ffmpeg -hide_banner -loglevel error -y -stream_loop 11 -i "$src" -an -vf fps=30 \
    -c:v libx264 -preset veryfast -profile:v high -b:v 6M -maxrate 6M -bufsize 12M \
    -g 60 -bf 0 -pix_fmt yuv420p "$out"
fi
ls -la "$DATA"/yolox_*-int8-ov "$DATA/video"
