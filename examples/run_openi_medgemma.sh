#!/usr/bin/env bash
# Run 1 of the SAE architecture comparison: MedGemma 4B on IU X-Ray (Open-I), on a GPU box.
#
#   export HF_TOKEN=...      # account with access to google/medgemma-4b-it
#   bash examples/run_openi_medgemma.sh [workdir]          # TEST=1: 48 studies, tiny budgets
#
# 1. data      Open-I JSONL + the DICOM originals they use, from the encrypted bucket
# 2. extract   MedGemma activations (bf16) at llm.9/17/22/29 for train and eval
# 3. calibrate JumpReLU initial thresholds and sparsity coefficients per target L0
# 4. train     TopK, BatchTopK, Matryoshka at each target L0 and JumpReLU at the
#              calibrated coefficients, all 16k wide on COMPARE_LAYER, same tokens;
#              evaluated with the Gemma Scope 2 SAEs of that layer (EV, L0, dead,
#              CE loss recovered, on image and text rows)
# 5. analyze   sparse probing and absorption for every SAE (examples/analyze_saes.py)
# 6. save      activations, SAEs and results to b2crypt:runs/<run name> (not the DICOMs,
#              already in the bucket, nor Gemma Scope, public)
#
# Every step skips work already on disk, so a failed run can be re-run.
set -euo pipefail

WORK=${1:-runs/openi}
LAYERS=${LAYERS:-"llm.9 llm.17 llm.22 llm.29"}
COMPARE_LAYER=${COMPARE_LAYER:-llm.17}
TOKENS=${TOKENS:-10_000_000}
D_SAE=${D_SAE:-16384}
L0S=${L0S:-"32 64 128"}
PY=${PY:-"python"}
REMOTE=${REMOTE:-b2crypt:datasets/openi}
RUN_NAME=${RUN_NAME:-run1-openi-medgemma}
LIMIT=()
CALIB_TOKENS=3_000_000
if [[ ${TEST:-0} == 1 ]]; then
  LIMIT=(--limit 48)
  TOKENS=300_000
  CALIB_TOKENS=200_000
  L0S="64"
  RUN_NAME="test-$RUN_NAME"
fi
: "${HF_TOKEN:?set HF_TOKEN to a token with access to google/medgemma-4b-it}"
mkdir -p "$WORK/data"
t0=$SECONDS
step() { echo; echo "== $(date '+%H:%M:%S') [$(((SECONDS - t0) / 60)) min] $*"; }

step "1/6 data from $REMOTE"
rclone copy "$REMOTE" "$WORK/data" --include "openi_{train,eval}.jsonl" --include DATASET.json
$PY - "$WORK/data" "${LIMIT[@]}" <<'EOF'
import json, sys
from pathlib import Path
root = Path(sys.argv[1]); limit = int(sys.argv[3]) if len(sys.argv) > 3 else None
files = []
for split in ("train", "eval"):
    rows = [json.loads(l) for l in open(root / f"openi_{split}.jsonl")][:limit]
    if limit:
        (root / f"openi_{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    files += [r["image"] for r in rows]
(root / "files.txt").write_text("\n".join(sorted(set(files))) + "\n")
print(f"{len(set(files))} DICOMs to fetch")
EOF
rclone copy "$REMOTE" "$WORK/data" --files-from "$WORK/data/files.txt" --transfers 32 \
  --checkers 32 --stats 60s --stats-one-line
# the bucket copy is verified (cryptcheck) at upload; check sizes against the manifest
n=$(wc -l <"$WORK/data/files.txt"); have=$(cd "$WORK/data" && xargs -a files.txt ls 2>/dev/null | wc -l)
[[ $have == "$n" ]] || { echo "missing DICOMs: $have of $n"; exit 1; }

step "2/6 activations ($LAYERS)"
for split in train eval; do
  if ! grep -qs '"complete": true' "$WORK/acts-$split/manifest.json"; then
    $PY examples/extract_medgemma.py "$WORK/data/openi_$split.jsonl" "$WORK/acts-$split" \
      --points $LAYERS --batch-size 8 --overwrite "${LIMIT[@]}"
  fi
done
$PY - "$WORK" <<'EOF'
import sys, torch, sextante
for split in ("train", "eval"):
    s = sextante.ActivationStore(f"{sys.argv[1]}/acts-{split}")
    for p in s.points:
        if not all(f.exists() for f in s.shard_paths(p)):
            print(f"{split} {p}: not on disk, skipped"); continue
        n = bad = 0
        for sh in s.iter_shards(p):
            n += len(sh)
            bad += (~torch.isfinite(sh.acts.float())).any(1).sum().item()
        print(f"{split} {p}: {n} rows, non-finite rows {bad}")
        assert bad == 0, "non-finite activations"
EOF

LAYER_NUM=${COMPARE_LAYER#llm.}
GS_DIR="$WORK/gemma-scope-2"
$PY - <<EOF
from huggingface_hub import snapshot_download
snapshot_download("google/gemma-scope-2-4b-it", local_dir="$GS_DIR", allow_patterns=[
    "resid_post/layer_${LAYER_NUM}_width_16k_l0_*/config.json",
    "resid_post/layer_${LAYER_NUM}_width_16k_l0_*/params.safetensors"])
EOF
GS=("$GS_DIR"/resid_post/layer_"$LAYER_NUM"_width_16k_l0_*)
CMP="$WORK/compare-$COMPARE_LAYER"
COMMON=(--eval-store "$WORK/acts-eval" --d-sae "$D_SAE" --tokens "$TOKENS"
  --model google/medgemma-4b-it --data "$WORK/data/openi_eval.jsonl")

step "3/6 JumpReLU calibration for L0 $L0S"
if [[ ! -f "$CMP/calib/calibration.json" ]]; then
  $PY examples/calibrate_jumprelu.py "$WORK/acts-train" "$COMPARE_LAYER" "$CMP/calib" \
    --targets $L0S --d-sae "$D_SAE" --tokens "$CALIB_TOKENS"
fi
JUMP=$($PY -c "import json; c = json.load(open('$CMP/calib/calibration.json'));
print(' '.join(f\"{int(t)}:{x['threshold']:.4g}:{x['coef']:.4g}\" for t, x in zip(c['targets'], c['chosen'])))")
echo "JumpReLU (target:threshold:coef): $JUMP"

step "4/6 train and compare on $COMPARE_LAYER"
first=1
for k in $L0S; do
  extra=()
  [[ $first == 1 ]] && extra=(--gemma-scope "${GS[@]}") && first=0
  $PY examples/compare_saes.py "$WORK/acts-train" "$COMPARE_LAYER" "$CMP/k$k" \
    --archs topk batchtopk matryoshka --k "$k" "${COMMON[@]}" "${extra[@]}"
done
for spec in $JUMP; do
  IFS=: read -r target thr coef <<<"$spec"
  $PY examples/compare_saes.py "$WORK/acts-train" "$COMPARE_LAYER" "$CMP/j$target" \
    --archs jumprelu --jumprelu-threshold "$thr" --l0-coef "$coef" "${COMMON[@]}"
done

step "5/6 sparse probing and absorption"
ln -sfn "$(realpath "$CMP")" "$WORK/compare"
$PY examples/analyze_saes.py "$WORK" "$COMPARE_LAYER" --gemma-scope "${GS[@]}" \
  $([[ ${TEST:-0} == 1 ]] && echo "--min-positives 5 --min-child 2")

step "6/6 save results to b2crypt:runs/$RUN_NAME"
# SKIP_ACTS=1: the activations are already in the bucket (run 1)
rclone copy "$WORK" "b2crypt:runs/$RUN_NAME" --exclude "data/**" \
  --exclude "gemma-scope-2/**" --exclude "compare/**" \
  $([[ ${SKIP_ACTS:-0} == 1 ]] && echo "--exclude acts-*/** --exclude analysis/*/scan-*/**") \
  --transfers 16 --stats 60s --stats-one-line
step "done in $(((SECONDS - t0) / 60)) min"
