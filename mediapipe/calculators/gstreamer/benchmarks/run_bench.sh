#!/usr/bin/env bash
# Runs the gst_bench matrix inside the build container, from the repo root:
#   bash mediapipe/calculators/gstreamer/benchmarks/run_bench.sh
# Env: PIPELINES, MODELS (short names), STREAMS (list), REPS, WARMUP, FRAMES,
#      DEVICE, RENDER_NODE, HINT, EXTRA (more gst_bench flags), OUT_DIR.
set -uo pipefail
PIPELINES=${PIPELINES:-"ocv mpi"}
MODELS=${MODELS:-"yolox_s yolox_x"}
STREAMS=${STREAMS:-"1 2 4 8"}
REPS=${REPS:-3}
WARMUP=${WARMUP:-100}
FRAMES=${FRAMES:-1500}
DEVICE=${DEVICE:-GPU}
RENDER_NODE=${RENDER_NODE:-/dev/dri/renderD128}
HINT=${HINT:-THROUGHPUT}
EXTRA=${EXTRA:-}
MODEL_DIR=${MODEL_DIR:-$PWD/mediapipe/models}
VIDEO=${VIDEO:-$MODEL_DIR/video/people_1080p30_6M.mp4}
OUT_DIR=${OUT_DIR:-$PWD/logs/bench/$(date +%Y%m%d_%H%M%S)}
BIN=${BIN:-bazel-bin/mediapipe/calculators/gstreamer/benchmarks/gst_bench}

mkdir -p "$OUT_DIR"
results="$OUT_DIR/results.txt"
echo "# $(date -Is) host=$(hostname) device=$DEVICE node=$RENDER_NODE hint=$HINT" \
  "warmup=$WARMUP frames=$FRAMES video=$VIDEO extra=$EXTRA" \
  "loadavg=$(cut -d' ' -f1-3 /proc/loadavg)" >> "$results"
for model in $MODELS; do
  for streams in $STREAMS; do
    for pipeline in $PIPELINES; do
      for rep in $(seq 1 "$REPS"); do
        log="$OUT_DIR/${pipeline}_${model}_s${streams}_r${rep}.log"
        # shellcheck disable=SC2086
        timeout 900 stdbuf -oL "$BIN" --pipeline="$pipeline" \
          --model="$MODEL_DIR/${model}-int8-ov/$model.xml" --video="$VIDEO" \
          --device="$DEVICE" --render_node="$RENDER_NODE" --hint="$HINT" \
          --streams="$streams" --warmup="$WARMUP" --frames="$FRAMES" $EXTRA \
          > "$log" 2>&1
        code=$?
        line=$(grep -m1 '^RESULT' "$log" ||
          echo "RESULT pipeline=$pipeline model=$model.xml streams=$streams FAILED exit=$code")
        echo "rep=$rep $line" | tee -a "$results"
      done
    done
  done
done
echo "results: $results"
