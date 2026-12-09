#!/usr/bin/env bash
# Run 2 on one pod with 2 GPUs (unattended; stops the pod at the end or at DEADLINE_UTC).
#
# GPU 0: SAE comparison on llm.9 and llm.29 (TopK/BatchTopK/Matryoshka/JumpReLU @ L0 64)
# GPU 1: SAE comparison on llm.22; token-level absorption on llm.17 (run-1 SAEs);
#        PadChest-GR: MedGemma llm.17 activations + sparse probing with its clean labels
# All jobs run at the same time.
# Each layer run also gets token-level absorption. Activations come from run 1 (bucket).
#
#   setsid nohup bash examples/run2.sh </dev/null >/dev/null 2>&1 &
cd /root/sextante || exit 1
export HF_TOKEN=$(cat /root/.cache/huggingface/token) PY=.venv/bin/python OMP_NUM_THREADS=12
DEADLINE_UTC=${DEADLINE_UTC:-17:22}
LOGS=runs/logs
SH=runs/shared
mkdir -p $LOGS

stop_pod() {
  rclone copy $LOGS b2crypt:runs/run2/logs >>$LOGS/run2.log 2>&1
  POD=$(tr '\0' '\n' </proc/1/environ | sed -n 's/^RUNPOD_POD_ID=//p')
  curl -sS https://api.runpod.io/graphql -H "Content-Type: application/json" \
    -H "Authorization: Bearer $(cat /root/.runpod_stop_key)" \
    -d "{\"query\":\"mutation { podStop(input: {podId: \\\"$POD\\\"}) { id desiredStatus } }\"}" \
    >>$LOGS/run2.log 2>&1
}
upload_all() {  # results only (activations of run 1 are already in the bucket)
  for w in runs/openi-llm.*; do
    rclone copy "$w" "b2crypt:runs/run2/${w#runs/}" --exclude "data/**" --exclude "acts-*/**" \
      --exclude "gemma-scope-2/**" --exclude "compare/**" --exclude "analysis/*/scan-*/**" \
      --transfers 16 >>$LOGS/run2.log 2>&1
  done
  rclone copy runs/padchest-gr "b2crypt:runs/run2/padchest-gr" --exclude "data/**" \
    --exclude "compare/**" --exclude "gemma-scope-2/**" --exclude "analysis/*/scan-*/**" \
    --transfers 16 >>$LOGS/run2.log 2>&1
}
# watchdog: whatever happens, save and stop before the deadline
(
  while [[ $(date -u +%H:%M) < $DEADLINE_UTC ]]; do sleep 30; done
  echo "DEADLINE $(date -u)" >>$LOGS/run2.log
  upload_all
  stop_pod
) &
WATCHDOG=$!

for f in dl-acts dl-saes dl-gr pip; do
  until grep -qs "_OK" $LOGS/$f.log; do sleep 10; done
done
echo "downloads done $(date -u)" >>$LOGS/run2.log

gemma_scope() {  # Gemma Scope 2 resid_post SAEs (16k) of one layer
  $PY - "$1" "$2" <<'EOF'
import sys
from huggingface_hub import snapshot_download
snapshot_download("google/gemma-scope-2-4b-it", local_dir=sys.argv[2], allow_patterns=[
    f"resid_post/layer_{sys.argv[1]}_width_16k_l0_*/config.json",
    f"resid_post/layer_{sys.argv[1]}_width_16k_l0_*/params.safetensors"])
EOF
}

# Open-I DICOMs once (needed for the spliced loss), shared by every layer
D=$SH/openi-data
mkdir -p $D
rclone copy b2crypt:datasets/openi $D --include "openi_{train,eval}.jsonl" --include DATASET.json
$PY -c "
import json; rows=[json.loads(l) for s in ('train','eval') for l in open('$D/openi_'+s+'.jsonl')]
open('$D/files.txt','w').write('\n'.join(sorted({r['image'] for r in rows}))+'\n')"
rclone copy b2crypt:datasets/openi $D --files-from $D/files.txt --transfers 32 --checkers 32 \
  >>$LOGS/run2.log 2>&1

layer() {  # layer number, GPU
  local L=llm.$1 W=runs/openi-llm.$1
  mkdir -p $W
  ln -sfn "$(realpath $SH/acts-train)" $W/acts-train
  ln -sfn "$(realpath $SH/acts-eval)" $W/acts-eval
  ln -sfn "$(realpath $D)" $W/data
  CUDA_VISIBLE_DEVICES=$2 COMPARE_LAYER=$L L0S=64 SKIP_ACTS=1 RUN_NAME=run2/openi-$L \
    bash examples/run_openi_medgemma.sh $W >$LOGS/$L.log 2>&1
  echo "$L comparison exit $? $(date -u)" >>$LOGS/run2.log
  CUDA_VISIBLE_DEVICES=$2 $PY examples/token_absorption.py $W $L \
    --saes $(dirname $(ls $W/compare/*/*/cfg.json)) \
    --gemma-scope $W/gemma-scope-2/resid_post/layer_$1_width_16k_l0_* >$LOGS/$L-tokens.log 2>&1
  echo "$L token absorption exit $? $(date -u)" >>$LOGS/run2.log
  rclone copy $W/analysis "b2crypt:runs/run2/openi-$L/analysis" \
    --exclude "*/scan-*/**" >>$LOGS/run2.log 2>&1
}

token17() {  # token-level absorption for the run-1 SAEs (llm.17)
  local W=runs/openi-llm.17
  mkdir -p $W
  ln -sfn "$(realpath $SH/acts-train)" $W/acts-train
  ln -sfn "$(realpath $SH/acts-eval)" $W/acts-eval
  ln -sfn "$(realpath $SH/compare-llm.17)" $W/compare
  gemma_scope 17 $W/gemma-scope-2 >>$LOGS/run2.log 2>&1
  CUDA_VISIBLE_DEVICES=1 $PY examples/token_absorption.py $W llm.17 \
    --saes $(dirname $(ls $W/compare/*/*/cfg.json)) \
    --gemma-scope $W/gemma-scope-2/resid_post/layer_17_width_16k_l0_* \
    >$LOGS/llm.17-tokens.log 2>&1
  echo "llm.17 token absorption exit $? $(date -u)" >>$LOGS/run2.log
  rclone copy $W/analysis "b2crypt:runs/run2/openi-llm.17/analysis" >>$LOGS/run2.log 2>&1
}

padchest_gr() {  # clean-label probing on PadChest-GR (llm.17, run-1 SAEs)
  local W=runs/padchest-gr
  mkdir -p $W
  ln -sfn "$(realpath $SH/padchest-gr)" $W/data
  ln -sfn "$(realpath $SH/compare-llm.17)" $W/compare
  $PY - $W/data <<'EOF'
import json, sys
from collections import Counter
from pathlib import Path
root = Path(sys.argv[1])
rows = [json.loads(l) for l in open(root / "padchest_gr.jsonl")]
count = Counter(l for r in rows for l in r["labels"])
keep = sorted(l for l, n in count.items() if n >= 40)
for split, names in (("train", ("train", "validation")), ("eval", ("test",))):
    with open(root / f"gr_{split}.jsonl", "w") as fh:
        for r in rows:
            if r["split"] not in names:
                continue
            out = {k: r[k] for k in ("id", "study", "image", "split", "sex", "age", "labels",
                                     "normal", "source_min", "source_max")}
            out["report"] = r["report_en"]
            out |= {"has_" + l.replace(" ", "_"): l in r["labels"] for l in keep}
            fh.write(json.dumps(out) + "\n")
print(f"{len(keep)} labels with >= 40 studies: {keep}")
EOF
  for s in train eval; do
    CUDA_VISIBLE_DEVICES=1 $PY examples/extract_medgemma.py $W/data/gr_$s.jsonl $W/acts-$s \
      --points llm.17 --batch-size 16 --overwrite
  done
  echo "padchest-gr extraction exit $? $(date -u)" >>$LOGS/run2.log
  gemma_scope 17 $W/gemma-scope-2
  CUDA_VISIBLE_DEVICES=1 $PY examples/analyze_saes.py $W llm.17 --rows image \
    --gemma-scope $W/gemma-scope-2/resid_post/layer_17_width_16k_l0_*
  echo "padchest-gr analysis exit $? $(date -u)" >>$LOGS/run2.log
}

pids=()
layer 9 0 & pids+=($!)
sleep 60  # let the first run fetch the shared Open-I files before the others check them
layer 22 1 & pids+=($!)
layer 29 0 & pids+=($!)
token17 & pids+=($!)
padchest_gr >$LOGS/padchest-gr.log 2>&1 & pids+=($!)
wait "${pids[@]}"
kill $WATCHDOG 2>/dev/null
echo "ALL DONE $(date -u)" >>$LOGS/run2.log
upload_all
stop_pod
