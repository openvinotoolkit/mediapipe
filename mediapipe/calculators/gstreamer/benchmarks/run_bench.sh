#!/usr/bin/env bash
# Runs the gst_bench matrix inside the build container, from the repo root:
#   bash mediapipe/calculators/gstreamer/benchmarks/run_bench.sh
# Env: PIPELINES, MODELS (short names), STREAMS (list), REPS, WARMUP, FRAMES,
#      DEVICE, RENDER_NODE, HINT, EXTRA (more gst_bench flags), OUT_DIR,
#      GPU_STAT=1 (sample gpu_stat.sh into <log>.gpu, add gpu_mem_peak_mib
#      and, with the xe driver, busy_<engine> to the result line, plus the
#      mean over the second half of the run of mhz_<gt>, thr_<gt>, cpu_mhz
#      and pkg_c, see gpu_stat.sh).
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
GPU_STAT=${GPU_STAT:-}
HERE=$(dirname "$(readlink -f "$0")")

gpu_summary() {
  awk '{
    for (i = 2; i <= NF; i++) {
      split($i, kv, "=")
      if (kv[1] == "gpu_resident_mib" && kv[2] > peak) peak = kv[2]
      if (kv[1] ~ /^(cyc|ref)_/) { if (!(kv[1] in first)) first[kv[1]] = kv[2]; last[kv[1]] = kv[2] }
      if (kv[1] ~ /^(mhz_|thr_|cpu_mhz$|pkg_c$)/) sample[kv[1], ++count[kv[1]]] = kv[2]
    }
  } END {
    printf " gpu_mem_peak_mib=%d", peak
    for (k in first) if (k ~ /^cyc_/) {
      name = substr(k, 5); span = last["ref_" name] - first["ref_" name]
      if (span > 0 && last[k] > first[k]) printf " busy_%s=%.2f", name, (last[k] - first[k]) / span
    }
    for (k in count) {
      sum = 0; from = int(count[k] / 2) + 1
      for (i = from; i <= count[k]; i++) sum += sample[k, i]
      printf " %s=%.2f", k, sum / (count[k] - from + 1)
    }
  }' "$1"
}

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
          > "$log" 2>&1 &
        wrapper=$!
        gpu=""
        if [[ -n "$GPU_STAT" ]]; then
          sleep 0.5
          bash "$HERE/gpu_stat.sh" "$(pgrep -P "$wrapper" | head -1)" 1 > "$log.gpu" 2>&1
        fi
        wait "$wrapper"
        code=$?
        ended=$(date +%s)
        [[ -n "$GPU_STAT" ]] && gpu=$(gpu_summary "$log.gpu")
        line=$(grep -m1 '^RESULT' "$log" ||
          echo "RESULT pipeline=$pipeline model=$model.xml streams=$streams FAILED exit=$code")
        echo "rep=$rep ended=$ended $line$gpu" | tee -a "$results"
      done
    done
  done
done
echo "results: $results"
