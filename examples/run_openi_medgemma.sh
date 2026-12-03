#!/usr/bin/env bash
# Run 1 of the SAE architecture comparison: MedGemma 4B on IU X-Ray (Open-I).
#
#   export HF_TOKEN=...            # account with access to google/medgemma-4b-it
#   bash examples/run_openi_medgemma.sh [workdir]
#
# Disk: ~2 GB data, ~8 GB model, ~30 GB activations (4 layers, bf16), ~1 GB SAEs.
# Every step skips work that is already on disk, so the script can be re-run.
set -euo pipefail

WORK=${1:-runs/openi}
LAYERS=${LAYERS:-"llm.9 llm.17 llm.22 llm.29"}
COMPARE_LAYER=${COMPARE_LAYER:-llm.17}
TOKENS=${TOKENS:-10_000_000}
D_SAE=${D_SAE:-16384}
K=${K:-64}
PY=${PY:-"uv run --group data python"}

: "${HF_TOKEN:?set HF_TOKEN to a token with access to google/medgemma-4b-it}"
mkdir -p "$WORK"

echo "== 1/4 data"
if [ ! -f "$WORK/data/openi_eval.jsonl" ]; then
  $PY examples/prepare_openi.py "$WORK/data"
fi

echo "== 2/4 activations ($LAYERS)"
for split in train eval; do
  if [ ! -f "$WORK/acts-$split/manifest.json" ] || ! grep -q '"complete": true' "$WORK/acts-$split/manifest.json"; then
    $PY examples/extract_medgemma.py "$WORK/data/openi_$split.jsonl" "$WORK/acts-$split" \
      --points $LAYERS --batch-size 8 --overwrite
  fi
done

echo "== 3/4 Gemma Scope 2 SAEs for $COMPARE_LAYER"
LAYER_NUM=${COMPARE_LAYER#llm.}
GS_DIR="$WORK/gemma-scope-2"
$PY - <<EOF
from huggingface_hub import snapshot_download
snapshot_download(
    "google/gemma-scope-2-4b-it",
    local_dir="$GS_DIR",
    allow_patterns=[f"resid_post/layer_${LAYER_NUM}_width_16k_l0_*/config.json",
                    f"resid_post/layer_${LAYER_NUM}_width_16k_l0_*/params.safetensors"],
)
EOF

echo "== 4/4 compare SAE architectures on $COMPARE_LAYER"
$PY examples/compare_saes.py "$WORK/acts-train" "$COMPARE_LAYER" "$WORK/compare-$COMPARE_LAYER" \
  --eval-store "$WORK/acts-eval" --d-sae "$D_SAE" --k "$K" --tokens "$TOKENS" \
  --gemma-scope "$GS_DIR"/resid_post/layer_"$LAYER_NUM"_width_16k_l0_* \
  --model google/medgemma-4b-it --data "$WORK/data/openi_eval.jsonl"
