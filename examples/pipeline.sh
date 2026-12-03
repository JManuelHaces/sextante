# Shared steps for storing a dataset in the bucket. Source it from a per-dataset script:
#
#   source examples/pipeline.sh
#   pipeline_start padchest-gr 7
#   step "prepare" python examples/prepare_padchest_gr.py raw/padchest-gr meta data/padchest-gr
#   step "dataset card" card data/padchest-gr padchest-gr examples/prepare_padchest_gr.py "notes"
#   step "check local copy" check_local data/padchest-gr
#   step "check against original" python examples/verify_stored.py source data/padchest-gr raw/...
#   step "upload" upload data/padchest-gr
#   step "check upload (cryptcheck)" check_upload data/padchest-gr
#   step "download sample and compare" check_roundtrip data/padchest-gr
#   step "delete local copies" cleanup data/padchest-gr raw/padchest-gr
#   pipeline_end
#
# Every line of the log carries the time; each step logs when it starts, how long it took,
# and the pipeline stops at the first failure (marked FAILED in the log and status file),
# so ``cleanup`` placed last only deletes local files once every check has passed.
# Watch it with:  tail -f $LOG_DIR/<key>.log      Status of all runs:  cat $LOG_DIR/*.status

set -Eeuo pipefail
LOG_DIR=${LOG_DIR:-/root/logs}
REMOTE=${REMOTE:-b2crypt:datasets}
PY=${PY:-/root/venv/bin/python}
SCRIPTS=${SCRIPTS:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
CATALOG=${CATALOG:-$SCRIPTS/../docs/datasets.json}
COMMIT=${COMMIT:-}

log() { printf '%s  %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"; }
fmt() { printf '%dh%02dm%02ds' $(($1 / 3600)) $(($1 % 3600 / 60)) $(($1 % 60)); }
status() { echo "$(date '+%H:%M:%S')  $KEY  $*" >"$LOG_DIR/$KEY.status"; }

on_fail() {
    [[ $BASHPID == "$$" ]] || return 1 # report once, from the main shell
    trap - ERR
    log "FAILED at step $STEP/$N_STEPS ($STEP_NAME) after $(fmt $(($(date +%s) - T_START)))"
    status "FAILED at [$STEP/$N_STEPS] $STEP_NAME"
    exit 1
}

pipeline_start() {
    KEY=$1
    N_STEPS=$2
    STEP=0
    T_START=$(date +%s)
    mkdir -p "$LOG_DIR"
    exec > >(tee -a "$LOG_DIR/$KEY.log") 2>&1
    trap on_fail ERR
    log "==== $KEY: $N_STEPS steps ===="
}

step() {
    STEP_NAME=$1
    shift
    STEP=$((STEP + 1))
    local t
    t=$(date +%s)
    log "---- [$STEP/$N_STEPS] $STEP_NAME"
    status "[$STEP/$N_STEPS] $STEP_NAME (since $(date '+%H:%M:%S'))"
    "$@"
    log "---- [$STEP/$N_STEPS] $STEP_NAME: OK in $(fmt $(($(date +%s) - t)))"
}

pipeline_end() {
    log "==== $KEY: DONE in $(fmt $(($(date +%s) - T_START))) ===="
    status "DONE in $(fmt $(($(date +%s) - T_START)))"
}

card() { # folder key script notes
    "$PY" "$SCRIPTS/dataset_card.py" "$1" "$2" --catalog "$CATALOG" --script "$3" \
        ${COMMIT:+--commit "$COMMIT"} --notes "$4"
}

check_local() { # folder
    (cd "$1" && md5sum -c --quiet checksums.md5)
    log "md5sum -c: $(wc -l <"$1/checksums.md5") files match checksums.md5"
}

upload() { # folder
    rclone copy "$1" "$REMOTE/$KEY" --transfers 32 --checkers 32 \
        --stats 30s --stats-one-line --stats-log-level NOTICE
}

check_upload() { # folder
    rclone cryptcheck "$1" "$REMOTE/$KEY" --one-way --checkers 64
}

check_roundtrip() { # folder
    "$PY" "$SCRIPTS/verify_stored.py" remote "$1" "$REMOTE/$KEY" --sample "${SAMPLE:-25}"
}

cleanup() { # paths to delete (only reached when every earlier step passed)
    log "free before: $(df -h --output=avail / | tail -1 | tr -d ' ')"
    rm -rf -- "$@"
    log "deleted: $* (free now: $(df -h --output=avail / | tail -1 | tr -d ' '))"
}
