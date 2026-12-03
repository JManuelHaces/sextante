"""Write ``DATASET.json`` and ``checksums.md5`` into a prepared dataset folder.

``DATASET.json`` = the dataset's entry in ``docs/datasets.json`` (source, version, terms,
citations) plus what was actually stored: preparation date, script and sextante commit,
file counts and sizes. ``checksums.md5`` lists the MD5 of every file (``md5sum -c``
compatible), so any copy can be verified later. Run it after the preparation script and
before uploading the folder::

    python examples/dataset_card.py data/padchest-gr padchest-gr \
        --script examples/prepare_padchest_gr.py --notes "originals byte for byte"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

CATALOG = Path(__file__).resolve().parent.parent / "docs" / "datasets.json"
SKIP = {"DATASET.json", "checksums.md5"}


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(CATALOG.parent), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("key", help="entry in docs/datasets.json")
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument("--script", default=None, help="preparation script used")
    parser.add_argument("--commit", default=None, help="sextante commit (default: git HEAD)")
    parser.add_argument("--notes", default="")
    parser.add_argument(
        "--include-md5",
        type=Path,
        default=None,
        help="md5sum-format list of files stored but no longer local (uploaded in batches)",
    )
    parser.add_argument("--include-sizes", type=Path, default=None, help="path<TAB>bytes")
    args = parser.parse_args()

    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    if args.key not in catalog:
        raise SystemExit(f"{args.key!r} not in {args.catalog}")
    files = sorted(p for p in args.folder.rglob("*") if p.is_file() and p.name not in SKIP)
    lines, sizes, kinds = [], 0, Counter()
    for p in files:
        rel = p.relative_to(args.folder).as_posix()
        lines.append(f"{md5_file(p)}  {rel}")
        sizes += p.stat().st_size
        kinds[p.suffix.lower() or "(none)"] += 1
    if args.include_md5:
        local = {p.relative_to(args.folder).as_posix() for p in files}
        extra = [ln for ln in args.include_md5.read_text().splitlines() if ln.strip()]
        sizes_of = dict(
            ln.split("\t") for ln in args.include_sizes.read_text().splitlines() if ln.strip()
        )
        for ln in extra:
            rel = ln.split("  ", 1)[1]
            if rel in local:
                raise SystemExit(f"{rel} is both local and in --include-md5")
            lines.append(ln)
            sizes += int(sizes_of[rel])
            kinds[Path(rel).suffix.lower() or "(none)"] += 1
        lines.sort(key=lambda ln: ln.split("  ", 1)[1])
    (args.folder / "checksums.md5").write_text("\n".join(lines) + "\n", encoding="utf-8")

    rows = {}
    for jsonl in args.folder.glob("*.jsonl"):
        with open(jsonl, encoding="utf-8") as fh:
            rows[jsonl.name] = sum(1 for line in fh if line.strip())
    card = {
        **catalog[args.key],
        "key": args.key,
        "stored": {
            "prepared_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "script": args.script,
            "sextante_commit": args.commit or git_commit(),
            "n_files": len(lines),
            "total_bytes": sizes,
            "files_by_type": dict(kinds),
            "jsonl_rows": rows,
            "checksums": "checksums.md5 (md5sum -c compatible)",
            "notes": args.notes,
        },
    }
    (args.folder / "DATASET.json").write_text(
        json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"{len(lines)} files, {sizes / 1e9:.2f} GB -> {args.folder}/DATASET.json")


if __name__ == "__main__":
    main()
