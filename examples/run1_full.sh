#!/usr/bin/env bash
# Unattended run 1 on the GPU pod: full comparison, executed notebook, everything saved
# to the bucket, then the pod stops itself (also after a failure: activations, SAEs and
# logs are uploaded first, so nothing has to be recomputed).
#
#   setsid nohup bash examples/run1_full.sh </dev/null >/dev/null 2>&1 &
cd /root/sextante || exit 1
export HF_TOKEN=$(cat /root/.cache/huggingface/token) PY=.venv/bin/python
RUN=runs/openi
DEST=b2crypt:runs/run1-openi-medgemma
LOG=runs/full.log
if bash examples/run_openi_medgemma.sh "$RUN" >"$LOG" 2>&1; then
  (cd notebooks && RUN=../$RUN ../.venv/bin/python -m nbconvert --to notebook --execute \
    run1_openi.ipynb --output run1_openi.executed.ipynb) >>"$LOG" 2>&1
  rclone copy notebooks/run1_openi.executed.ipynb "$DEST" >>"$LOG" 2>&1
  rclone purge b2crypt:runs/test-run1-openi-medgemma >>"$LOG" 2>&1
  echo "RUN1 DONE $(date -u)" >>"$LOG"
else
  echo "RUN1 FAILED $(date -u); saving what exists" >>"$LOG"
  rclone copy "$RUN" "$DEST" --exclude "data/**" --exclude "gemma-scope-2/**" \
    --exclude "compare/**" --transfers 16 >>"$LOG" 2>&1
fi
rclone copy runs "$DEST/logs" --include "*.log" >>"$LOG" 2>&1
POD=$(tr '\0' '\n' </proc/1/environ | sed -n 's/^RUNPOD_POD_ID=//p')
curl -sS https://api.runpod.io/graphql -H "Content-Type: application/json" \
  -H "Authorization: Bearer $(cat /root/.runpod_stop_key)" \
  -d "{\"query\":\"mutation { podStop(input: {podId: \\\"$POD\\\"}) { id desiredStatus } }\"}" >>"$LOG" 2>&1
