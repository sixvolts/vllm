#!/usr/bin/env bash
# Sample GPU telemetry while a load test runs. Kept because this box has a
# suspected power-wiring fault: a hang with a power or thermal excursion in the
# seconds before it is a very different bug from a hang without one.
#   gpu_watch.sh <seconds> [interval] > watch.csv
DUR="${1:-1800}"; IVL="${2:-10}"; END=$(( $(date +%s) + DUR ))
HDR=0
while [ "$(date +%s)" -lt "$END" ]; do
  T=$(date +%s)
  rocm-smi --showtemp --showpower --showmeminfo vram --csv 2>/dev/null \
    | tr -d '\r' | grep -E '^(device|card)' \
    | while IFS= read -r line; do
        case "$line" in
          device*) [ "$HDR" = 0 ] && { echo "ts,$line"; HDR=1; } ;;
          card*)   echo "$T,$line" ;;
        esac
      done
  HDR=1
  sleep "$IVL"
done
