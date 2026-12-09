#!/bin/bash
# Run one resumable store job on a RunPod pod, then stop the pod whatever happens, so an
# unattended run never burns the balance (an empty balance deletes the pod and its disk).
# The store scripts keep every verified piece and its manifest in the bucket, so stopping
# after a failure loses nothing: rerun to resume. The logs are copied to the bucket first.
#
#   COMMIT=<sha> setsid nohup bash scripts/run_and_stop.sh padchest \
#       /root/venv/bin/python scripts/store_padchest.py data/padchest </dev/null >/dev/null 2>&1 &
#
# Needs /root/.runpod_stop_key (mode 0600): an API key allowed to stop this pod.
cd /root || exit 1
KEY=$1
shift
LOGS=/root/logs
mkdir -p "$LOGS"
log() { echo "$(date '+%Y-%m-%d %H:%M:%S')  $*" | tee -a "$LOGS/run.log"; }
state() { cat "$LOGS/$KEY.status" 2>/dev/null; }

log "start $KEY (commit ${COMMIT:-unset}): $*"
for attempt in 1 2 3; do
    log "$KEY: attempt $attempt"
    "$@" >>"$LOGS/$KEY.log" 2>&1
    [[ $(state) == *DONE* ]] && break
    log "$KEY: attempt $attempt failed ($(state))"
    [[ $(state) == *quota* || $(state) == *402* ]] && break # provider quota: retrying won't help
    [[ $attempt -lt 3 ]] && sleep 300
done
log "$KEY: final state: $(state)"
log "bucket $KEY: $(rclone size "b2crypt:datasets/$KEY" 2>&1 | tr '\n' ' ')"

rclone copy "$LOGS" "b2crypt:logs/$KEY-$(date +%Y%m%d-%H%M)" >/dev/null 2>&1 &&
    log "logs copied to b2crypt:logs/"
POD=$(tr '\0' '\n' </proc/1/environ | sed -n 's/^RUNPOD_POD_ID=//p')
log "stopping pod $POD"
curl -sS https://api.runpod.io/graphql -H "Content-Type: application/json" \
    -H "Authorization: Bearer $(cat /root/.runpod_stop_key)" \
    -d "{\"query\":\"mutation { podStop(input: {podId: \\\"$POD\\\"}) { id desiredStatus } }\"}" \
    >>"$LOGS/run.log" 2>&1
