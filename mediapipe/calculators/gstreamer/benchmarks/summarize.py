#!/usr/bin/env python3
"""Markdown table of run_bench.sh results, mean over reps.

Usage: summarize.py logs/bench/<run>/results.txt [...]
"""
import collections
import re
import statistics as st
import sys

KEY = ("model", "pipeline", "streams", "nireq", "hint", "auto_batch", "batch_timeout", "queue")

rows = collections.OrderedDict()
for path in sys.argv[1:]:
    for line in open(path):
        if not line.startswith("rep="):
            continue
        d = dict(re.findall(r"(\w+)=(\S+)", line))
        if "fps" not in d:
            print("FAILED:", line.strip())
            continue
        rows.setdefault(tuple(d.get(k, "") for k in KEY), []).append(d)


def mean(v, key):
    return st.mean(float(x[key]) for x in v)


print("| model | pipeline | streams | nireq | reps | FPS | SD | FPS/stream min | "
      "lat p50 ms | lat p99 ms | CPU cores | CPU ms/frame | det/frame |")
print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for key, v in rows.items():
    k = dict(zip(KEY, key))
    fps = [float(x["fps"]) for x in v]
    sd = st.stdev(fps) if len(fps) > 1 else 0.0
    print(f"| {k['model']} | {k['pipeline']} | {k['streams']} | {k['nireq']} | {len(v)} | "
          f"{st.mean(fps):.1f} | {sd:.1f} | {min(float(x['fps_stream_min']) for x in v):.1f} | "
          f"{mean(v, 'lat_p50_ms'):.2f} | {mean(v, 'lat_p99_ms'):.2f} | "
          f"{mean(v, 'cpu_cores'):.2f} | {mean(v, 'cpu_ms_per_frame'):.2f} | "
          f"{mean(v, 'det_per_frame'):.2f} |")
