#!/usr/bin/env bash
# Run 3 on two pods (unattended; each saves to b2crypt:runs/run3 and stops itself at the end
# or at DEADLINE_UTC).
#
#   ROLE=A  3 GPUs: seeds 1 and 2 of the run-1 SAEs on Open-I llm.17 (TopK/BatchTopK/
#           Matryoshka at L0 32 and 64, JumpReLU at the run-1 calibrated coefficients), then
#           per seed token-level absorption, PadChest-GR probing and image-level absorption;
#           image-level absorption for the run-1 SAEs (seed 0) and Gemma Scope.
#   ROLE=B  1 GPU: PadChest-GR with Spanish reports (llm.17 activations) and the EN/ES
#           comparison; causal interventions on report generation (ablate / steer latents).
#
# Inputs are downloaded beforehand (runs/logs/dl-*.log end with DL_OK).
#   ROLE=A setsid nohup bash examples/run3.sh </dev/null >/dev/null 2>&1 &
cd /root/sextante || exit 1
export HF_TOKEN=$(cat /root/.cache/huggingface/token) PY=.venv/bin/python OMP_NUM_THREADS=8
ROLE=${ROLE:?ROLE=A or ROLE=B}
DEADLINE_UTC=${DEADLINE_UTC:-18:15}
LOGS=runs/logs
OUT=b2crypt:runs/run3
mkdir -p $LOGS
log() { echo "$(date -u +%H:%M:%S) $*" >>$LOGS/run3-$ROLE.log; }

upload() {
  rclone copy runs "$OUT" --exclude "acts-*/**" --exclude "openi/**" --exclude "gemma-scope-2/**" \
    --exclude "padchest-gr/data/**" --exclude "padchest-gr/acts-*/**" --exclude "*/scan-*/**" \
    --exclude "run2/**" --transfers 16 >>$LOGS/upload-$ROLE.log 2>&1
  rclone copy $LOGS "$OUT/logs" >>$LOGS/upload-$ROLE.log 2>&1
}
stop_pod() {
  [[ ${NO_STOP:-0} == 1 ]] && return
  POD=$(tr '\0' '\n' </proc/1/environ | sed -n 's/^RUNPOD_POD_ID=//p')
  curl -sS https://api.runpod.io/graphql -H "Content-Type: application/json" \
    -H "Authorization: Bearer $(cat /root/.runpod_stop_key)" \
    -d "{\"query\":\"mutation { podStop(input: {podId: \\\"$POD\\\"}) { id desiredStatus } }\"}" \
    >>$LOGS/run3-$ROLE.log 2>&1
}
(
  while [[ $(date -u +%H:%M) < $DEADLINE_UTC ]]; do sleep 30; done
  log DEADLINE
  upload
  stop_pod
) &
WATCHDOG=$!
for f in $LOGS/dl-*.log; do until grep -qs DL_OK "$f"; do sleep 10; done; done
log "downloads done"

GS=runs/gemma-scope-2/resid_post/layer_17_width_16k_l0_
R1=runs/openi/compare-llm.17

seed_train() {  # seed config gpu
  local s=$1 c=$2 W=runs/seeds/seed$1/$2
  if [[ $c == k* ]]; then
    args=(--archs topk batchtopk matryoshka --k "${c#k}")
  else
    local i=$([[ $c == j32 ]] && echo 0 || echo 1)
    read -r thr coef < <($PY -c "import json; c = json.load(open('$R1/calib/calibration.json'))
x = c['chosen'][$i]; print(x['threshold'], x['coef'])")
    args=(--archs jumprelu --jumprelu-threshold "$thr" --l0-coef "$coef")
  fi
  CUDA_VISIBLE_DEVICES=$3 $PY examples/compare_saes.py runs/openi/acts-train llm.17 "$W" \
    --eval-store runs/openi/acts-eval --d-sae 16384 --tokens 10_000_000 --seed "$s" "${args[@]}" \
    >$LOGS/seed$s-$c.log 2>&1
  log "seed$s $c exit $?"
}

seed_analyze() {  # seed gpu
  local s=$1 D=runs/seeds/seed$1 W=runs/gr-seed$1
  local saes=$(dirname $(ls $D/*/*/cfg.json))
  CUDA_VISIBLE_DEVICES=$2 $PY examples/token_absorption.py runs/openi llm.17 --saes $saes \
    --out runs/seeds/token_absorption-seed$s.json >$LOGS/seed$s-tokens.log 2>&1
  log "seed$s token absorption exit $?"
  mkdir -p $W
  for x in data acts-train acts-eval; do ln -sfn "$(realpath runs/padchest-gr/$x)" $W/$x; done
  ln -sfn "$(realpath $D)" $W/compare
  CUDA_VISIBLE_DEVICES=$2 $PY examples/analyze_saes.py $W llm.17 --rows image \
    >$LOGS/seed$s-gr-probing.log 2>&1
  log "seed$s GR probing exit $?"
  CUDA_VISIBLE_DEVICES=$2 $PY examples/image_absorption.py runs/padchest-gr llm.17 \
    --data runs/padchest-gr/data/padchest_gr.jsonl --saes $saes \
    --out runs/seeds/image_absorption-seed$s.json >$LOGS/seed$s-image.log 2>&1
  log "seed$s image absorption exit $?"
  upload
}

if [[ $ROLE == A ]]; then
  pids=()
  (seed_train 1 k32 0; seed_train 1 j32 0; seed_train 2 j64 0) & pids+=($!)
  (seed_train 1 k64 1; seed_train 1 j64 1; seed_train 2 j32 1) & pids+=($!)
  (seed_train 2 k32 2; seed_train 2 k64 2) & pids+=($!)
  # seed 0 (run-1 SAEs) + Gemma Scope, image-level absorption, alongside the training
  (CUDA_VISIBLE_DEVICES=2 $PY examples/image_absorption.py runs/padchest-gr llm.17 \
    --data runs/padchest-gr/data/padchest_gr.jsonl \
    --saes $R1/k32/{topk,batchtopk,matryoshka} $R1/k64/{topk,batchtopk,matryoshka} \
    $R1/j32/jumprelu $R1/j64/jumprelu --gemma-scope ${GS}medium \
    --out runs/seeds/image_absorption-seed0.json >$LOGS/seed0-image.log 2>&1
   log "seed0 image absorption exit $?") & pids+=($!)
  wait "${pids[@]}"
  seed_analyze 1 0 & a=$!
  seed_analyze 2 1 & b=$!
  wait $a $b
else
  D=runs/padchest-gr/data
  pids=()
  (
    $PY examples/prepare_gr_lang.py $D en >>$LOGS/es.log 2>&1
    $PY examples/prepare_gr_lang.py $D es >>$LOGS/es.log 2>&1
    for s in eval train; do
      $PY examples/extract_medgemma.py $D/gr_${s}_es.jsonl runs/padchest-gr-es/acts-$s \
        --points llm.17 --batch-size 16 --overwrite >>$LOGS/es.log 2>&1
      log "ES extraction $s exit $?"
    done
    $PY examples/en_es_transfer.py runs/padchest-gr runs/padchest-gr-es llm.17 \
      --saes $R1/k32/{topk,batchtopk,matryoshka} $R1/k64/{topk,batchtopk,matryoshka} \
      $R1/j32/jumprelu $R1/j64/jumprelu --gemma-scope ${GS}medium \
      >$LOGS/en_es.log 2>&1
    log "EN/ES analysis exit $?"
  ) & pids+=($!)
  (
    $PY examples/intervene_reports.py --data-dir $D --probing runs/run2/padchest-gr-probing.json \
      --saes $R1/k64/topk $R1/k64/matryoshka --n 40 --out runs/intervene/intervene-llm.17.json \
      >$LOGS/intervene.log 2>&1
    log "intervention exit $?"
  ) & pids+=($!)
  wait "${pids[@]}"
fi
kill $WATCHDOG 2>/dev/null
log "ALL DONE"
upload
stop_pod
