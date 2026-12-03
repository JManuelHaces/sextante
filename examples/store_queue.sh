#!/bin/bash
# Run every remaining dataset upload one after another on the storage pod, then stop the
# pod if (and only if) every dataset finished with all checks passed. Each store script
# is resumable, so a failed run is retried (up to 3 attempts, 5 minutes apart); nothing
# unverified is ever deleted. Progress: tail -f /root/logs/queue.log (and per dataset).
#
#   COMMIT=<sha> setsid nohup bash scripts/store_queue.sh </dev/null >/dev/null 2>&1 &
cd /root || exit 1
PY=/root/venv/bin/python
LOGS=/root/logs
mkdir -p "$LOGS"

log() {
    echo "$(date '+%Y-%m-%d %H:%M:%S')  $*" >>"$LOGS/queue.log"
    echo "$(date '+%H:%M:%S')  queue  $*" >"$LOGS/queue.status"
}
state() { cat "$LOGS/$1.status" 2>/dev/null; }

wait_done() { # key -> 0 if DONE, 1 if FAILED
    while true; do
        case "$(state "$1")" in
        *DONE*) return 0 ;;
        *FAILED*) return 1 ;;
        esac
        sleep 60
    done
}

attempts() { # key command... : run up to 3 times until its status says DONE
    local key=$1
    shift
    for attempt in 1 2 3; do
        log "$key: attempt $attempt"
        "$@" >>"$LOGS/$key.log" 2>&1
        [[ $(state "$key") == *DONE* ]] && { log "$key: DONE"; return 0; }
        log "$key: attempt $attempt failed ($(state "$key"))"
        sleep 300
    done
    return 1
}

declare -A RESULT
log "start (commit ${COMMIT:-unset})"

log "openi: waiting for the running pipeline"
if wait_done openi; then RESULT[openi]=DONE; else RESULT[openi]=FAILED; fi
log "openi: ${RESULT[openi]}"

if attempts padchest-test "$PY" scripts/store_padchest.py data/padchest-test --zips 38 \
    --remote b2crypt:test/padchest-test; then
    rclone purge b2crypt:test >>"$LOGS/queue.log" 2>&1
    RESULT[padchest-test]=DONE
else
    RESULT[padchest-test]=FAILED
fi

if attempts chexpert-plus "$PY" scripts/store_chexpert_plus.py data/chexpert-plus; then
    RESULT[chexpert-plus]=DONE
else
    RESULT[chexpert-plus]=FAILED
fi

if [[ ${RESULT[padchest-test]} == DONE ]]; then
    if attempts padchest "$PY" scripts/store_padchest.py data/padchest; then
        RESULT[padchest]=DONE
    else
        RESULT[padchest]=FAILED
    fi
else
    RESULT[padchest]="SKIPPED (test failed)"
fi

if [[ ${RESULT[openi]} != DONE ]]; then # the NLM server may have blocked us earlier: retry
    rm -rf data/openi
    mv "$LOGS/openi.log" "$LOGS/openi-failed-$(date +%s).log" 2>/dev/null
    if attempts openi bash scripts/store_openi.sh; then RESULT[openi]=DONE; fi
fi

summary=""
for k in openi padchest-test chexpert-plus padchest; do summary+="$k=${RESULT[$k]} "; done
log "bucket: $(rclone lsf b2crypt:datasets | tr '\n' ' ')"
for k in padchest-gr openi chexpert-plus padchest; do
    log "  $k: $(rclone size "b2crypt:datasets/$k" 2>&1 | tr '\n' ' ')"
done
if [[ $summary == *FAILED* || $summary == *SKIPPED* ]]; then
    log "FINISHED WITH PROBLEMS: $summary (pod left running for inspection)"
    exit 1
fi
log "ALL DONE: $summary; stopping the pod"
export $(tr '\0' '\n' </proc/1/environ | grep -E '^RUNPOD_(API_KEY|POD_ID)=' | xargs)
runpodctl stop pod "$RUNPOD_POD_ID" >>"$LOGS/queue.log" 2>&1 ||
    log "could not stop the pod by itself: stop it from the RunPod console"
