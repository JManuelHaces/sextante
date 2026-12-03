#!/bin/bash
# Store Open-I in the bucket from the official NLM archives (DICOM, PNG, XML reports),
# originals byte for byte, extracted while downloading. Run from the folder holding
# scripts/ (these examples) and docs/ (datasets.json):
#
#   TEST=1 nohup bash scripts/store_openi.sh &     # test batch: 40 DICOMs -> b2crypt:test
#   COMMIT=<sextante sha> nohup bash scripts/store_openi.sh &
#   tail -f /root/logs/openi.log
source "$(dirname "$0")/pipeline.sh"
NLM=https://openi.nlm.nih.gov/imgs/collections
KEY_NAME=openi
LIMIT=()
if [[ ${TEST:-0} == 1 ]]; then
    KEY_NAME=openi-test
    REMOTE=b2crypt:test
    LIMIT=(--limit-files 40)
fi
OUT=data/$KEY_NAME

fetch() { # archive dest [extra args]
    local name=$1 dest=$2
    shift 2
    "$PY" "$SCRIPTS/fetch_archive.py" "$NLM/$name" "$OUT/$dest" \
        --manifest "$OUT/archives/$name" --connections "${CONNECTIONS:-6}" --chunk-mb 64 "$@"
}

check_archives() {
    "$PY" "$SCRIPTS/verify_stored.py" manifest "$OUT" "$OUT/archives/NLMCXR_reports.tgz.md5" --prefix meta/
    "$PY" "$SCRIPTS/verify_stored.py" manifest "$OUT" "$OUT/archives/NLMCXR_png.tgz.md5" --prefix png/
    "$PY" "$SCRIPTS/verify_stored.py" manifest "$OUT" "$OUT/archives/NLMCXR_dcm.tgz.md5" --prefix images/
}

pipeline_start $KEY_NAME 11
step "download + extract reports (NLMCXR_reports.tgz)" \
    fetch NLMCXR_reports.tgz meta --expect-bytes 1112632
step "download + extract PNGs (NLMCXR_png.tgz)" \
    fetch NLMCXR_png.tgz png --expect-bytes 1360814128
step "download + extract DICOMs (NLMCXR_dcm.tgz)" \
    fetch NLMCXR_dcm.tgz images --expect-bytes 80694582486 "${LIMIT[@]}"
step "prepare (describe DICOMs, reports jsonl)" "$PY" "$SCRIPTS/prepare_openi.py" "$OUT"
step "dataset card + checksums" card "$OUT" openi examples/store_openi.sh \
    "Official NLM archives extracted byte for byte: images/ DICOM (NLMCXR_dcm.tgz), png/ NLM PNGs (NLMCXR_png.tgz), meta/ XML reports (NLMCXR_reports.tgz); archives/ holds each archive's URL, size, Last-Modified, MD5 and per-file MD5s from the stream."
step "check local copy (md5sum -c)" check_local "$OUT"
step "check files against the archive streams" check_archives
step "upload" upload "$OUT"
step "check upload (rclone cryptcheck)" check_upload "$OUT"
step "download sample and compare" check_roundtrip "$OUT"
step "delete local copies" cleanup "$OUT"
pipeline_end
