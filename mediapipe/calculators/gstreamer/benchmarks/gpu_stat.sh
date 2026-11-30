#!/usr/bin/env bash
# Samples DRM fdinfo of one process (no root needed, same PID namespace):
#   gpu_stat.sh <pid> [interval_s]
# Prints per sample: elapsed s, GPU memory of the process (MiB, summed over
# its DRM clients), system MemAvailable (MiB), process RSS (MiB) and raw
# engine counters: xe cyc_<engine>/ref_<engine> (busy = delta cyc / delta ref),
# i915 ns_<engine> (busy = delta ns / delta t). rcs/ccs = render/compute,
# vcs = decode, vecs = video post-processing.
# xe only, for the GPU the process uses: mhz_<gt> (actual frequency, 0 = idle),
# thr_<gt> (1 = throttled) and why_<gt> (throttle reasons). Also cpu_mhz (mean
# over all CPUs) and pkg_c (CPU package temperature).
set -u
pid=$1
interval=${2:-1}
start=$(date +%s.%N)
pdev=""
pkg_zone=$(grep -l x86_pkg_temp /sys/class/thermal/thermal_zone*/type 2>/dev/null | head -1)
while [[ -d /proc/$pid ]]; do
  avail=$(awk '/^MemAvailable:/ {print int($2 / 1024)}' /proc/meminfo)
  rss=$(awk '/^VmRSS:/ {print int($2 / 1024)}' "/proc/$pid/status" 2>/dev/null)
  if [[ -z $pdev ]]; then
    pdev=$(grep -h '^drm-pdev:' /proc/"$pid"/fdinfo/* 2>/dev/null | awk 'NR == 1 {print $2}')
  fi
  extra=" cpu_mhz=$(awk '{s += $1} END {if (NR) printf "%d", s / NR / 1000}' \
    /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq 2>/dev/null)"
  [[ -n $pkg_zone ]] && extra+=" pkg_c=$(($(<"${pkg_zone%type}temp") / 1000))"
  for freq in /sys/bus/pci/devices/${pdev:-none}/tile*/gt*/freq0; do
    [[ -r $freq/act_freq ]] || continue
    gt=$(basename "$(dirname "$freq")")
    why=$(grep -l '^1' "$freq"/throttle/reason_* 2>/dev/null | sed 's/.*reason_//' | paste -sd+)
    extra+=" mhz_$gt=$(<"$freq/act_freq") thr_$gt=$(cat "$freq/throttle/status" 2>/dev/null || echo 0)"
    extra+=" why_$gt=${why:-none}"
  done
  cat /proc/"$pid"/fdinfo/* 2>/dev/null | awk -v t="$(date +%s.%N)" \
    -v start="$start" -v avail="$avail" -v rss="$rss" -v extra="$extra" '
    function bytes(v, unit) {
      if (unit == "KiB") return v * 1024
      if (unit == "MiB") return v * 1048576
      return v
    }
    /^drm-client-id:/ { skip = seen[$2]++ }
    skip { next }
    /^drm-resident-/ { resident += bytes($2, $3) }
    /^drm-total-(gtt|system|stolen|memory|vram|local)/ { total += bytes($2, $3) }
    /^drm-cycles-/ { name = substr($1, 12); sub(":", "", name); cycles[name] += $2 }
    /^drm-total-cycles-/ { name = substr($1, 18); sub(":", "", name); if ($2 > ref[name]) ref[name] = $2 }
    /^drm-engine-[a-z-]+:/ && !/capacity/ { name = substr($1, 12); sub(":", "", name); busy_ns[name] += $2 }
    END {
      printf "t=%.1f gpu_resident_mib=%d gpu_total_mib=%d mem_avail_mib=%d rss_mib=%d", t - start, resident / 1048576, total / 1048576, avail, rss
      for (name in cycles) printf " cyc_%s=%.0f ref_%s=%.0f", name, cycles[name], name, ref[name]
      for (name in busy_ns) printf " ns_%s=%.0f", name, busy_ns[name]
      printf "%s\n", extra
    }'
  sleep "$interval"
done
