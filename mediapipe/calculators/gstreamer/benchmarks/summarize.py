#!/usr/bin/env python3
"""Markdown table of run_bench.sh results, mean over reps.

Usage: summarize.py logs/bench/<run>/results.txt [...]
"""
import collections
import os
import re
import statistics as st
import sys

KEY = ("run", "model", "pipeline", "streams", "nireq", "hint", "auto_batch", "batch_timeout", "queue",
       "decode_queue")
# Appended by run_bench.sh with GPU_STAT=1.
GPU = re.compile(r"^(gpu_mem_peak_mib|busy_\w+|mhz_\w+|thr_\w+|cpu_mhz|pkg_c)$")

rows = collections.OrderedDict()
for path in sys.argv[1:]:
    for line in open(path):
        if not line.startswith("rep="):
            continue
        d = dict(re.findall(r"(\w+)=(\S+)", line))
        if "fps" not in d:
            print("FAILED:", path, line.strip())
            continue
        d["run"] = os.path.basename(os.path.dirname(os.path.abspath(path)))
        rows.setdefault(tuple(d.get(k, "") for k in KEY), []).append(d)


def mean(v, key):
    return st.mean(float(x[key]) for x in v)


print("| run | model | pipeline | streams | decode queue | reps | FPS | SD | FPS/stream min | "
      "lat p50 ms | lat p99 ms | CPU cores | CPU ms/frame | det/frame | GPU |")
print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
for key, v in rows.items():
    k = dict(zip(KEY, key))
    fps = [float(x["fps"]) for x in v]
    sd = st.stdev(fps) if len(fps) > 1 else 0.0
    gpu_keys = sorted({name for x in v for name in x if GPU.match(name)})
    gpu = " ".join(f"{name}={st.mean(float(x[name]) for x in v if name in x):.2f}" for name in gpu_keys)
    print(f"| {k['run']} | {k['model']} | {k['pipeline']} | {k['streams']} | {k['decode_queue']} | {len(v)} | "
          f"{st.mean(fps):.1f} | {sd:.1f} | {min(float(x['fps_stream_min']) for x in v):.1f} | "
          f"{mean(v, 'lat_p50_ms'):.2f} | {mean(v, 'lat_p99_ms'):.2f} | "
          f"{mean(v, 'cpu_cores'):.2f} | {mean(v, 'cpu_ms_per_frame'):.2f} | "
          f"{mean(v, 'det_per_frame'):.2f} | {gpu} |")
