#!/bin/bash
# Store PadChest-GR in the bucket: originals byte for byte, card, five checks. Run from a
# folder holding raw/padchest-gr (PadChest_GR.zip.001-037), meta/ (grounded_reports json,
# master_table.csv.zip), scripts/ (these examples) and docs/ (datasets.json):
#
#   COMMIT=<sextante sha> nohup bash scripts/store_padchest_gr.sh &
#   tail -f /root/logs/padchest-gr.log
source "$(dirname "$0")/pipeline.sh"
OUT=data/padchest-gr

copy_meta() {
    mkdir -p "$OUT/meta"
    cp meta/grounded_reports_20240819.json meta/master_table.csv.zip "$OUT/meta/"
}

pipeline_start padchest-gr 9
step "prepare (extract, copy originals, reports)" \
    "$PY" "$SCRIPTS/prepare_padchest_gr.py" raw/padchest-gr meta "$OUT" --workers 16
step "copy original metadata" copy_meta
step "dataset card + checksums" card "$OUT" padchest-gr examples/prepare_padchest_gr.py \
    "Original PNGs byte for byte (16-bit) from PadChest_GR.zip.001-037; meta/ holds the original grounded_reports json and master table."
step "check local copy (md5sum -c)" check_local "$OUT"
step "check images against the original download" \
    "$PY" "$SCRIPTS/verify_stored.py" source "$OUT" raw/padchest-gr/extracted/PadChest_GR
step "upload" upload "$OUT"
step "check upload (rclone cryptcheck)" check_upload "$OUT"
step "download sample and compare" check_roundtrip "$OUT"
step "delete local copies" cleanup "$OUT" raw/padchest-gr
pipeline_end
