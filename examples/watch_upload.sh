#!/bin/bash
# Live upload progress: bash watch_upload.sh <key> <local folder>   (Ctrl+C to quit)
KEY=$1; DIR=$2; REMOTE=${REMOTE:-b2crypt:datasets}
total=$(find "$DIR" -type f -printf "%s\n" | awk "{s+=\$1} END {print s+0}"); n_total=$(find "$DIR" -type f | wc -l)
prev=""; prev_t=""
while true; do
  read -r n bytes < <(rclone size "$REMOTE/$KEY" --json 2>/dev/null | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["count"], d["bytes"])')
  now=$(date +%s)
  pct=$(( 100 * bytes / total ))
  filled=$(( pct / 4 )); bar=$(printf "%${filled}s" | tr " " "#")$(printf "%$((25 - filled))s" | tr " " ".")
  if [[ -n $prev ]] && (( now > prev_t )); then
    rate=$(( (bytes - prev) / (now - prev_t) ))
    eta=$(( rate > 0 ? (total - bytes) / rate : 0 ))
    extra=$(printf "%5.1f MB/s  ETA %dm%02ds" "$(echo "$rate/1000000" | bc -l)" $((eta/60)) $((eta%60)))
  else extra="(measuring speed...)"; fi
  printf "%s  [%s] %3d%%  %6.2f / %.2f GB  %d/%d files  %s\n" "$(date +%H:%M:%S)" "$bar" "$pct" \
    "$(echo "$bytes/1000000000" | bc -l)" "$(echo "$total/1000000000" | bc -l)" "$n" "$n_total" "$extra"
  (( n >= n_total && bytes >= total )) && { echo "upload complete (verification continues in the pipeline log)"; break; }
  prev=$bytes; prev_t=$now; sleep 30
done
