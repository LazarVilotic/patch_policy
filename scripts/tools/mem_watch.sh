#!/bin/bash
# Samples memory every 5 s for processes matching $1; kills them if MemAvailable drops below $3 GB.
# Usage: mem_watch.sh <pgrep pattern> <csv out> <min_available_gb>
PAT="$1"; OUT="$2"; MINGB="${3:-12}"
echo "time,mem_available_gb,run_rss_sum_gb,run_gpu_mib,n_procs" > "$OUT"
while true; do
  PIDS=$(pgrep -f "$PAT" | paste -sd, -)
  AVAIL_KB=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
  RSS_KB=0; GPU=0; N=0
  if [ -n "$PIDS" ]; then
    RSS_KB=$(ps -o rss= -p "$PIDS" 2>/dev/null | awk '{s+=$1} END {print s+0}')
    GPU=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F", " -v l=",$PIDS," 'index(l, ","$1",") {s+=$2} END {print s+0}')
    N=$(echo "$PIDS" | tr , "\n" | wc -l)
  fi
  echo "$(date +%H:%M:%S),$(awk -v k=$AVAIL_KB 'BEGIN{printf "%.1f", k/1048576}'),$(awk -v k=$RSS_KB 'BEGIN{printf "%.1f", k/1048576}'),$GPU,$N" >> "$OUT"
  if [ "$AVAIL_KB" -lt $((MINGB * 1048576)) ] && [ -n "$PIDS" ]; then
    echo "$(date +%H:%M:%S),WATCHDOG: MemAvailable below ${MINGB} GB, killing run" >> "$OUT"
    pkill -f "$PAT"
  fi
  sleep 5
done
