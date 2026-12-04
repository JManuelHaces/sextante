"""Store CheXpert Plus in the bucket: the original PNGs byte for byte plus the tables.

720 GB do not fit on the machine, so images go in resumable batches: download (64 parallel
requests to the Redivis REST API), check every file's MD5 against the MD5 Redivis
publishes, ``md5sum -c`` on disk, upload, ``rclone cryptcheck``, download a random sample
back and compare, delete, next batch. A batch that finished is never redone, so the run
can be restarted after any failure. Layout in ``b2crypt:datasets/chexpert-plus``::

    images/{train,valid}/patientXXXXX/studyN/viewK_<frontal|lateral>.png   originals
    meta/df_chexpert_plus_240401.csv          report + demographics table (Redivis export)
    meta/redivis_index_png_{train,valid}.csv  Redivis file index: id, name, size, MD5
    meta/chexpert_labels/*.json, meta/radgraph_xl/*.json
    manifests/batch_NNNN.md5 / .sizes          per-batch checksums and sizes
    chexpert_plus.jsonl                         one row per image with a report
    checksums.md5, DATASET.json

Needs ``REDIVIS_API_TOKEN`` (Data scope) and the ``b2crypt`` remote::

    COMMIT=<sha> python examples/store_chexpert_plus.py data/chexpert-plus
    python examples/store_chexpert_plus.py data/chexpert-plus-test --limit-files 60 \
        --remote b2crypt:test/chexpert-plus-test
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from progress import Progress, fmt_seconds  # noqa: E402

DATASET = "chexpert_plus:5yyj"
REPORTS = "df_chexpert_plus_240401"
IMAGE_TABLES = {"train": "png_train:s6cj", "valid": "png_valid:41v9"}
META_TABLES = {
    "chexpert_labels": "chexpert_labels:pmec",
    "radgraph_xl": "radgraph_xl_annotations:8wdv",
}
API = "https://redivis.com/api/v1/rawFiles/"
KEY = "chexpert-plus"
LOG_DIR = Path(os.environ.get("LOG_DIR", "/root/logs"))


def log(msg: str) -> None:
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}", flush=True)


def status(key: str, msg: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / f"{key}.status").write_text(f"{datetime.now():%H:%M:%S}  {key}  {msg}\n")


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while block := fh.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def b64_to_hex(b64: str) -> str:
    return base64.b64decode(b64).hex()


def fetch(file_id: str, md5_b64: str, dest: Path, token: str, retries: int = 8) -> str:
    """Download one Redivis raw file, check it against the provider MD5, write it."""
    want = b64_to_hex(md5_b64)
    if dest.is_file() and md5_file(dest) == want:  # resumed batch: keep, do not re-download
        return want
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                API + file_id, headers={"Authorization": f"Bearer {token}"}
            )
            with urllib.request.urlopen(req, timeout=300) as r:
                data = r.read()
            got = hashlib.md5(data).hexdigest()
            if got != want:
                raise OSError(f"MD5 {got} != provider {want}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            return got
        except Exception as exc:  # noqa: BLE001
            if attempt == retries - 1 or getattr(exc, "code", None) == 402:
                raise  # 402 = Redivis monthly download quota reached: retrying will not help
            wait = min(60, 2**attempt)
            log(f"{dest.name}: {type(exc).__name__}: {exc}; retry in {wait}s")
            time.sleep(wait)
    raise AssertionError


def clean(value) -> str:
    if value is None:
        return ""
    text = " ".join(str(value).split())
    return "" if text.lower() in ("nan", "none", "<na>", "nat") else text


def build_jsonl(out: Path, reports, present: set[str]) -> int:
    rows = []
    for r in reports.itertuples(index=False):
        rel = "images/" + r.path_to_image.removesuffix(".jpg") + ".png"
        if rel not in present:
            continue
        findings, impression = clean(r.section_findings), clean(r.section_impression)
        parts = ([f"Findings: {findings}"] if findings else []) + (
            [f"Impression: {impression}"] if impression else []
        )
        age = clean(r.age)
        rows.append(
            {
                "id": "chexpert-plus-" + r.path_to_image.removesuffix(".jpg").replace("/", "-"),
                "image": rel,
                "split": clean(r.split),
                "patient": clean(r.deid_patient_id),
                "study_order": clean(r.patient_report_date_order),
                "frontal_lateral": clean(r.frontal_lateral),
                "ap_pa": clean(r.ap_pa),
                "report": " ".join(parts),
                "lang": "en",
                "findings": findings,
                "impression": impression,
                "hospital": "stanford",
                "sex": clean(r.sex),
                "age": float(age) if age else None,
                "race": clean(r.race),
                "ethnicity": clean(r.ethnicity),
                "insurance": clean(r.insurance_type),
                "interpreter_needed": clean(r.interpreter_needed),
                "recent_bmi": clean(r.recent_bmi),
                "deceased": clean(r.deceased),
            }
        )
    with open(out / "chexpert_plus.jsonl", "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def main() -> None:
    try:
        store()
    except BaseException as exc:
        log(f"FAILED: {type(exc).__name__}: {exc} (finished batches are kept; rerun to resume)")
        status(KEY_RUN, f"FAILED: {type(exc).__name__}: {exc}")
        raise


KEY_RUN = KEY


def store() -> None:
    global KEY_RUN
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--remote", default=f"b2crypt:datasets/{KEY}")
    parser.add_argument("--batch-files", type=int, default=15000)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--limit-files", type=int, default=None, help="test batch")
    parser.add_argument("--sample", type=int, default=10, help="round-trip files per batch")
    args = parser.parse_args()
    token = (
        os.environ.get("REDIVIS_API_TOKEN")
        or Path("~/.redivis_token").expanduser().read_text().strip()
    )
    os.environ["REDIVIS_API_TOKEN"] = token
    key = KEY_RUN = args.out.name
    scripts = Path(__file__).resolve().parent
    out, manifests = args.out, args.out / "manifests"
    meta = out / "meta"
    manifests.mkdir(parents=True, exist_ok=True)
    meta.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    # Resume from the bucket (survives losing the machine): finished batches and tables.
    for sub, local in (("manifests", manifests), ("meta", meta)):
        subprocess.run(["rclone", "copy", f"{args.remote}/{sub}", str(local)], check=False)

    import pandas as pd
    import redivis

    ds = redivis.organization("aimi").dataset(DATASET)

    # 1. Indexes and tables (small; kept locally until the end).
    status(key, "[1] indexes and tables")
    log("---- [1] Redivis file indexes, report table, labels")
    inventory = []
    for split, ref in IMAGE_TABLES.items():
        index_csv = meta / f"redivis_index_png_{split}.csv"
        if not index_csv.exists():
            ds.table(ref).to_pandas_dataframe(progress=False).to_csv(index_csv, index=False)
        idx = pd.read_csv(index_csv)
        inventory += [
            (r.file_id, f"images/{split}/{r.file_name}", int(r.size), r.md5_hash)
            for r in idx.itertuples(index=False)
        ]
    inventory.sort(key=lambda x: x[1])
    if args.limit_files:
        inventory = inventory[: args.limit_files]
    reports_csv = meta / f"{REPORTS}.csv"
    if not reports_csv.exists():
        ds.table(REPORTS).to_pandas_dataframe(progress=False).to_csv(reports_csv, index=False)
    for folder, ref in META_TABLES.items():
        for r in ds.table(ref).to_pandas_dataframe(progress=False).itertuples(index=False):
            dest = meta / folder / r.file_name
            if not dest.exists():
                fetch(r.file_id, r.md5_hash, dest, token)
    reports = pd.read_csv(reports_csv, dtype=str, keep_default_na=False)
    n_rows = build_jsonl(out, reports, {rel for _, rel, _, _ in inventory})
    log(
        f"{len(inventory)} images ({sum(s for *_, s, _ in inventory) / 1e9:.1f} GB), "
        f"{len(reports)} report rows, {n_rows} jsonl rows"
    )

    # 2. Image batches.
    batches = [
        inventory[i : i + args.batch_files] for i in range(0, len(inventory), args.batch_files)
    ]
    for b, batch in enumerate(batches):
        name = f"batch_{b:04d}"
        if (manifests / f"{name}.done").exists():
            continue
        t0 = time.time()
        label = f"[2] batch {b + 1}/{len(batches)}"
        status(key, f"{label} download (since {datetime.now():%H:%M:%S})")
        log(f"---- {label}: {len(batch)} files, {sum(x[2] for x in batch) / 1e9:.1f} GB")
        bar = Progress(len(batch), f"{label} download")
        lines = {}

        def job(item, bar=bar, lines=lines):
            file_id, rel, _, md5_b64 = item
            lines[rel] = fetch(file_id, md5_b64, out / rel, token)
            bar.update()

        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(job, batch))
        (manifests / f"{name}.md5").write_text(
            "".join(f"{lines[rel]}  {rel}\n" for _, rel, _, _ in batch), encoding="utf-8"
        )
        (manifests / f"{name}.sizes").write_text(
            "".join(f"{rel}\t{size}\n" for _, rel, size, _ in batch), encoding="utf-8"
        )
        log(f"{label}: {len(batch)}/{len(batch)} files match the provider MD5")
        status(key, f"{label} md5sum -c, upload, cryptcheck")
        subprocess.run(
            ["md5sum", "-c", "--quiet", str((manifests / f"{name}.md5").resolve())],
            cwd=out,
            check=True,
        )
        log(f"{label}: md5sum -c OK on disk")
        stats = ["--stats", "60s", "--stats-one-line", "--stats-log-level", "NOTICE"]
        local_images, remote_images = str(out / "images"), f"{args.remote}/images"
        run(["rclone", "copy", local_images, remote_images, "--transfers", "64", *stats])
        run(["rclone", "cryptcheck", local_images, remote_images, "--one-way", "--checkers", "64"])
        sample = random.Random(b).sample(batch, min(args.sample, len(batch)))
        with tempfile.TemporaryDirectory() as tmp:
            listing = Path(tmp) / "files.txt"
            listing.write_text("".join(f"{rel}\n" for _, rel, _, _ in sample))
            run(["rclone", "copy", args.remote, f"{tmp}/down", "--files-from", str(listing)])
            bad = [rel for _, rel, _, _ in sample if md5_file(Path(tmp, "down", rel)) != lines[rel]]
        if bad:
            raise SystemExit(f"{label}: round-trip mismatch {bad}")
        log(f"{label}: {len(sample)}/{len(sample)} random files downloaded, decrypted, identical")
        shutil.rmtree(out / "images")
        (manifests / f"{name}.done").write_text(datetime.now().isoformat())
        run(
            ["rclone", "copy", str(manifests), f"{args.remote}/manifests", "--include", f"{name}.*"]
        )
        log(f"---- {label}: OK in {fmt_seconds(time.time() - t0)} (local images deleted)")

    # 3. Card, checksums, metadata upload and final checks.
    status(key, "[3] card, metadata upload, final checks")
    log("---- [3] dataset card, checksums, metadata upload")
    md5s = [manifests / f"batch_{b:04d}.md5" for b in range(len(batches))]
    sizes = [manifests / f"batch_{b:04d}.sizes" for b in range(len(batches))]
    images_md5 = out / "manifests" / "images.md5"
    images_md5.write_text("".join(p.read_text() for p in md5s), encoding="utf-8")
    images_sizes = out / "manifests" / "images.sizes"
    images_sizes.write_text("".join(p.read_text() for p in sizes), encoding="utf-8")
    run([sys.executable, str(scripts / "dataset_card.py"), str(out), KEY,
         "--catalog", str(scripts.parent / "docs" / "datasets.json"),
         "--script", "examples/store_chexpert_plus.py",
         "--include-md5", str(images_md5), "--include-sizes", str(images_sizes),
         "--notes", "Original PNGs byte for byte from the Redivis file index (MD5 checked "
         "against Redivis per file), uploaded in batches; tables exported from Redivis "
         "v1.0; DICOMs not stored (available on Redivis)."]
        + (["--commit", os.environ["COMMIT"]] if os.environ.get("COMMIT") else []))  # fmt: skip
    run(["rclone", "copy", str(out), args.remote, "--transfers", "16"])
    run(["rclone", "cryptcheck", str(out), args.remote, "--one-way", "--checkers", "32"])
    got = json.loads(
        subprocess.run(["rclone", "size", args.remote, "--json"], capture_output=True,
                       text=True, check=True).stdout
    )  # fmt: skip
    n_listed = len((out / "checksums.md5").read_text().splitlines())
    expected = n_listed + 2  # + DATASET.json and checksums.md5 themselves
    log(f"remote holds {got['count']} files, {got['bytes'] / 1e9:.1f} GB; expected {expected}")
    if got["count"] != expected:
        raise SystemExit("remote file count does not match checksums.md5")
    run([sys.executable, str(scripts / "verify_stored.py"), "remote", str(out), args.remote,
         "--sample", "5"])  # fmt: skip
    shutil.rmtree(out)
    log(f"==== {key}: DONE in {fmt_seconds(time.time() - t_start)} (local copy deleted) ====")
    status(key, f"DONE in {fmt_seconds(time.time() - t_start)}")


if __name__ == "__main__":
    main()
