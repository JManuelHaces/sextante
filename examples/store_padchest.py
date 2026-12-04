"""Store PadChest (BIMCV, 160,861 images in 52 zips, ~1 TB) in the bucket, zip by zip.

The share publishes no checksums, so each zip is verified as far as the source allows:
size equal to the server's listing, CRC-32 of every member on extraction (``7z``), and the
extracted names and sizes equal to the provider's ``N.zip.unzip-l.txt``. Then, as for
every dataset: per-file MD5 on disk, upload, ``rclone cryptcheck``, a random sample
downloaded back and compared, local copy deleted. The next zip downloads while the
current one is processed; finished zips are never redone: each zip's manifests go to the
bucket as soon as it is verified and are restored from there on start, so the run resumes
even on a new machine. Layout in
``b2crypt:datasets/padchest``::

    images/<ImageDir>/<ImageID>.png       originals (16-bit PNG), as in zip <ImageDir>
    meta/                                 CSV (labels, stemmed Spanish reports, DICOM
                                          tags), README, LICENSE, image counts, listings
    manifests/zip_NN.{md5,sizes,json}     checksums, sizes, zip size/MD5 per zip
    manifests/zip_NN.provenance.jsonl     bit depth and value range per image
    padchest.jsonl                        one row per image
    checksums.md5, DATASET.json

Needs the ``padchest`` rclone remote (BIMCV share, see the access e-mail)::

    COMMIT=<sha> python examples/store_padchest.py data/padchest
    python examples/store_padchest.py data/padchest-test --zips 38 \
        --remote b2crypt:test/padchest-test
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from cxr_images import describe  # noqa: E402
from progress import fmt_seconds  # noqa: E402

KEY = "padchest"
SOURCE = "padchest:"
CSV = "PADCHEST_chest_x_ray_images_labels_160K_01.02.19.csv.gz"
META_FILES = [CSV, "README.md", "LICENSE.md", "Verify_Zips_ImageCounts.csv.xlsx"]
LOG_DIR = Path(os.environ.get("LOG_DIR", "/root/logs"))
STATS = ["--stats", "60s", "--stats-one-line", "--stats-log-level", "NOTICE"]
KEY_RUN = KEY


def log(msg: str) -> None:
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}", flush=True)


def status(msg: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / f"{KEY_RUN}.status").write_text(f"{datetime.now():%H:%M:%S}  {KEY_RUN}  {msg}\n")


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=True, **kw)


def listing(remote: str) -> dict[str, int]:
    out = run(["rclone", "lsjson", remote], capture_output=True, text=True).stdout
    return {e["Name"]: e["Size"] for e in json.loads(out) if not e["IsDir"]}


def parse_unzip_l(text: str) -> dict[str, int]:
    """``unzip -l`` output -> {name: size} (files only)."""
    files = {}
    for line in text.splitlines():
        m = re.match(r"\s*(\d+)\s+\d{2}-\d{2}-\d{4}\s+\d{2}:\d{2}\s+(.+)$", line)
        if m and not m.group(2).endswith("/"):
            files[m.group(2)] = int(m.group(1))
    return files


def md5_and_describe(path: str) -> tuple[str, str, dict]:
    import hashlib

    data = Path(path).read_bytes()
    md5 = hashlib.md5(data).hexdigest()
    try:
        prov = describe(data)
    except Exception as exc:  # noqa: BLE001  (an unreadable PNG is still stored as shipped)
        prov = {"source_md5": md5, "describe_error": f"{type(exc).__name__}: {exc}"}
    return path, md5, prov


def download_zip(zip_name: str, size: int, raw: Path) -> Path:
    dest = raw / zip_name
    if dest.exists() and dest.stat().st_size == size:
        return dest
    raw.mkdir(parents=True, exist_ok=True)
    run(["rclone", "copyto", SOURCE + zip_name, str(dest), "--multi-thread-streams", "8", *STATS])
    if dest.stat().st_size != size:
        raise SystemExit(f"{zip_name}: {dest.stat().st_size} bytes, server lists {size}")
    return dest


def store() -> None:
    global KEY_RUN
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--remote", default=f"b2crypt:datasets/{KEY}")
    parser.add_argument("--raw", type=Path, default=Path("raw/padchest"))
    parser.add_argument("--zips", type=int, nargs="*", default=None, help="only these (test)")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--sample", type=int, default=10)
    args = parser.parse_args()
    out, raw = args.out, args.raw
    KEY_RUN = out.name
    manifests, meta = out / "manifests", out / "meta"
    manifests.mkdir(parents=True, exist_ok=True)
    meta.mkdir(parents=True, exist_ok=True)
    scripts = Path(__file__).resolve().parent
    t_start = time.time()

    # 0. Resume from the bucket: manifests of zips already stored (survives losing the pod).
    subprocess.run(["rclone", "copy", f"{args.remote}/manifests", str(manifests)], check=False)

    # 1. Metadata files and zip listings.
    status("[1] metadata")
    log("---- [1] metadata, provider listings")
    remote_files = listing(SOURCE)
    zips = sorted(
        (n for n in remote_files if re.fullmatch(r"\d+\.zip", n)), key=lambda n: int(n[:-4])
    )
    if args.zips is not None:
        zips = [z for z in zips if int(z[:-4]) in args.zips]
    for name in META_FILES + [f"{z}.unzip-l.txt" for z in zips]:
        dest = meta / name
        if not (dest.exists() and dest.stat().st_size == remote_files[name]):
            run(["rclone", "copyto", SOURCE + name, str(dest)])
        if dest.stat().st_size != remote_files[name]:
            raise SystemExit(f"{name}: size differs from the server listing")
    total = sum(remote_files[z] for z in zips)
    log(f"{len(zips)} zips, {total / 1e9:.1f} GB to process")

    # 2. Zips: download (next one in the background), verify, extract, upload, check, delete.
    todo = [z for z in zips if not (manifests / f"zip_{int(z[:-4]):02d}.done").exists()]
    prefetch: dict[str, threading.Thread] = {}
    errors: dict[str, BaseException] = {}

    def start_download(zip_name: str) -> None:
        def target():
            try:
                download_zip(zip_name, remote_files[zip_name], raw)
            except BaseException as exc:  # noqa: BLE001
                errors[zip_name] = exc

        t = threading.Thread(target=target, daemon=True)
        t.start()
        prefetch[zip_name] = t

    for i, zip_name in enumerate(todo):
        n = int(zip_name[:-4])
        tag = f"zip_{n:02d}"
        label = f"[2] zip {zip_name} ({zips.index(zip_name) + 1}/{len(zips)})"
        t0 = time.time()
        status(f"{label} download (since {datetime.now():%H:%M:%S})")
        log(f"---- {label}: {remote_files[zip_name] / 1e9:.1f} GB")
        if zip_name not in prefetch:
            start_download(zip_name)
        prefetch[zip_name].join()
        if zip_name in errors:
            raise errors[zip_name]
        if i + 1 < len(todo):
            start_download(todo[i + 1])
        zpath = raw / zip_name
        log(f"{label}: downloaded, {zpath.stat().st_size} bytes = server listing")

        status(f"{label} extract + verify")
        zip_md5 = run(["md5sum", str(zpath)], capture_output=True, text=True).stdout.split()[0]
        dest = out / "images" / str(n)
        if dest.exists():
            shutil.rmtree(dest)
        run(["7z", "x", "-y", "-bd", "-bso0", f"-o{dest}", str(zpath)])  # CRC checked
        expected = parse_unzip_l((meta / f"{zip_name}.unzip-l.txt").read_text(errors="replace"))
        got = {
            p.relative_to(dest).as_posix(): p.stat().st_size for p in dest.rglob("*") if p.is_file()
        }
        if got != expected:
            missing = set(expected) - set(got)
            extra = set(got) - set(expected)
            wrong = [k for k in set(got) & set(expected) if got[k] != expected[k]]
            raise SystemExit(
                f"{label}: extracted files differ from the provider listing "
                f"(missing {len(missing)}, extra {len(extra)}, size differs {len(wrong)})"
            )
        log(f"{label}: CRC ok, {len(got)} files = provider listing (names and sizes)")
        zpath.unlink()

        status(f"{label} md5 + provenance")
        md5s, provs = {}, []
        paths = sorted(str(p) for p in dest.rglob("*") if p.is_file())
        with ProcessPoolExecutor(args.workers) as pool:
            for path, md5, prov in pool.map(md5_and_describe, paths, chunksize=8):
                rel = Path(path).relative_to(out).as_posix()
                md5s[rel] = md5
                provs.append({"image": rel, **prov})
        (manifests / f"{tag}.md5").write_text("".join(f"{md5s[r]}  {r}\n" for r in sorted(md5s)))
        (manifests / f"{tag}.sizes").write_text(
            "".join(f"{r}\t{(out / r).stat().st_size}\n" for r in sorted(md5s))
        )
        with open(manifests / f"{tag}.provenance.jsonl", "w") as fh:
            for p in provs:
                fh.write(json.dumps(p) + "\n")
        (manifests / f"{tag}.json").write_text(
            json.dumps(
                {"zip": zip_name, "bytes": remote_files[zip_name], "md5": zip_md5,
                 "files": len(md5s), "verified": "size = server listing; CRC-32 on extraction; "
                 "names and sizes = provider unzip -l listing"},
                indent=2,
            )
        )  # fmt: skip
        run(["md5sum", "-c", "--quiet", str((manifests / f"{tag}.md5").resolve())], cwd=out)
        bits = sorted({p.get("source_bits", -1) for p in provs})
        unreadable = sum("describe_error" in p for p in provs)
        log(f"{label}: md5sum -c OK; bit depths {bits}; {unreadable} PNGs PIL cannot decode")

        status(f"{label} upload + cryptcheck")
        local, remote = str(out / "images"), f"{args.remote}/images"
        run(["rclone", "copy", local, remote, "--transfers", "32", *STATS])
        run(["rclone", "cryptcheck", local, remote, "--one-way", "--checkers", "64"])
        sample = random.Random(n).sample(sorted(md5s), min(args.sample, len(md5s)))
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "files.txt").write_text("".join(f"{r}\n" for r in sample))
            run(["rclone", "copy", args.remote, f"{tmp}/down", "--files-from", f"{tmp}/files.txt"])
            got_md5 = run(
                ["md5sum", *sample], cwd=f"{tmp}/down", capture_output=True, text=True
            ).stdout.split()[::2]
        if got_md5 != [md5s[r] for r in sample]:
            raise SystemExit(f"{label}: round-trip mismatch")
        log(f"{label}: {len(sample)}/{len(sample)} random files downloaded, decrypted, identical")
        shutil.rmtree(dest)
        (manifests / f"{tag}.done").write_text(datetime.now().isoformat())
        run(["rclone", "copy", str(manifests), f"{args.remote}/manifests", "--include", f"{tag}.*"])
        log(f"---- {label}: OK in {fmt_seconds(time.time() - t0)} (local copy deleted)")

    # 3. JSONL, card, metadata upload, final checks.
    status("[3] jsonl, card, final checks")
    log("---- [3] padchest.jsonl, dataset card, metadata upload")
    import pandas as pd

    df = pd.read_csv(meta / CSV, dtype=str, keep_default_na=False)
    prov = {}
    for p in manifests.glob("zip_*.provenance.jsonl"):
        for line in p.read_text().splitlines():
            row = json.loads(line)
            prov[row["image"]] = row
    n_rows = 0
    with open(out / "padchest.jsonl", "w", encoding="utf-8") as fh:
        for r in df.to_dict("records"):
            image = f"images/{r['ImageDir']}/{r['ImageID']}"
            if image not in prov:
                continue
            fh.write(
                json.dumps(
                    {"id": f"padchest-{r['ImageID']}", **prov[image], **r}, ensure_ascii=False
                )
                + "\n"
            )
            n_rows += 1
    log(f"padchest.jsonl: {n_rows} of {len(df)} CSV rows have a stored image")
    all_md5 = manifests / "images.md5"
    all_sizes = manifests / "images.sizes"
    all_md5.write_text("".join(p.read_text() for p in sorted(manifests.glob("zip_*.md5"))))
    all_sizes.write_text("".join(p.read_text() for p in sorted(manifests.glob("zip_*.sizes"))))
    run([sys.executable, str(scripts / "dataset_card.py"), str(out), KEY,
         "--catalog", str(scripts.parent / "docs" / "datasets.json"),
         "--script", "examples/store_padchest.py",
         "--include-md5", str(all_md5), "--include-sizes", str(all_sizes),
         "--notes", "Original 16-bit PNGs byte for byte from the BIMCV zips (no provider "
         "checksums: each zip verified by size, CRC-32 and the provider's unzip -l listing), "
         "uploaded zip by zip; meta/ holds the original CSV, README, LICENSE and listings."]
        + (["--commit", os.environ["COMMIT"]] if os.environ.get("COMMIT") else []))  # fmt: skip
    run(["rclone", "copy", str(out), args.remote, "--transfers", "16"])
    run(["rclone", "cryptcheck", str(out), args.remote, "--one-way", "--checkers", "32"])
    size = json.loads(
        run(["rclone", "size", args.remote, "--json"], capture_output=True, text=True).stdout
    )
    expected = len((out / "checksums.md5").read_text().splitlines()) + 2
    log(f"remote holds {size['count']} files, {size['bytes'] / 1e9:.1f} GB; expected {expected}")
    if size["count"] != expected:
        raise SystemExit("remote file count does not match checksums.md5")
    run(
        [
            sys.executable,
            str(scripts / "verify_stored.py"),
            "remote",
            str(out),
            args.remote,
            "--sample",
            "5",
        ]
    )
    shutil.rmtree(out)
    log(f"==== {KEY_RUN}: DONE in {fmt_seconds(time.time() - t_start)} (local copy deleted) ====")
    status(f"DONE in {fmt_seconds(time.time() - t_start)}")


def main() -> None:
    try:
        store()
    except BaseException as exc:
        log(f"FAILED: {type(exc).__name__}: {exc} (finished zips are kept; rerun to resume)")
        status(f"FAILED: {type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    main()
