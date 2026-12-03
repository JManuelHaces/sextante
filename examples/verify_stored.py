"""Independent checks of a stored dataset folder, beyond ``md5sum -c``.

``source``: every file under ``images/`` in ``checksums.md5`` is compared with the file at
the same relative path in the original download (re-read from disk), so the stored copy
is proven identical to what the provider shipped, not just consistent with itself::

    python examples/verify_stored.py source data/padchest-gr raw/padchest-gr/extracted/PadChest_GR

``manifest``: like ``source``, against the per-file MD5s that ``fetch_archive.py``
computed from the archive stream (for archives extracted on the fly, never on disk)::

    python examples/verify_stored.py manifest data/openi \
        data/openi/meta/archives/NLMCXR_dcm.tgz.md5 --prefix images/

``remote``: downloads every top-level file plus ``--sample`` random files from each folder
back from the bucket (through the crypt remote, i.e. decrypting) and checks their MD5
against the local copy, an end-to-end test that what is in the cloud can be read back::

    python examples/verify_stored.py remote data/padchest-gr b2crypt:datasets/padchest-gr

Exits non-zero on any mismatch or missing file.
"""

from __future__ import annotations

import argparse
import hashlib
import random
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from progress import Progress  # noqa: E402


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_checksums(folder: Path) -> dict[str, str]:
    out = {}
    for line in (folder / "checksums.md5").read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, rel = line.split("  ", 1)
            out[rel] = digest
    return out


def _check(job: tuple[str, str]) -> tuple[str, str | None]:
    path, expected = job
    p = Path(path)
    if not p.is_file():
        return path, "missing"
    return path, None if md5_file(p) == expected else "different"


def check_source(folder: Path, source: Path, prefix: str, workers: int) -> int:
    sums = {r: d for r, d in read_checksums(folder).items() if r.startswith(prefix)}
    jobs = [(str(source / rel[len(prefix) :]), d) for rel, d in sums.items()]
    bar = Progress(len(jobs), "source-check")
    bad = []
    with ProcessPoolExecutor(workers) as pool:
        for path, problem in pool.map(_check, jobs, chunksize=16):
            bar.update()
            if problem:
                bad.append((path, problem))
    for path, problem in bad[:20]:
        print(f"  {problem}: {path}")
    print(f"source-check: {len(jobs) - len(bad)}/{len(jobs)} identical to the original download")
    return len(bad)


def check_manifest(folder: Path, manifest: Path, prefix: str) -> int:
    stored = {
        r[len(prefix) :]: d for r, d in read_checksums(folder).items() if r.startswith(prefix)
    }
    expected = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, rel = line.split("  ", 1)
            expected[rel] = digest
    missing = [r for r in expected if r not in stored]
    different = [r for r in expected if r in stored and stored[r] != expected[r]]
    extra = [r for r in stored if r not in expected]
    for kind, items in (("missing", missing), ("different", different), ("not in archive", extra)):
        for r in items[:10]:
            print(f"  {kind}: {prefix}{r}")
    ok = len(expected) - len(missing) - len(different)
    print(
        f"manifest-check {manifest.name}: {ok}/{len(expected)} identical to the archive stream, "
        f"{len(extra)} stored files not in the archive"
    )
    return len(missing) + len(different) + len(extra)


def check_remote(folder: Path, remote: str, sample: int, seed: int) -> int:
    sums = read_checksums(folder)
    rng = random.Random(seed)
    groups: dict[str, list[str]] = {}
    for rel in sorted(sums):
        groups.setdefault(rel.split("/", 1)[0] if "/" in rel else "", []).append(rel)
    picked, summary = [], []
    for top, rels in groups.items():
        chosen = rels if not top else rng.sample(rels, min(sample, len(rels)))
        picked += chosen
        summary.append(f"{top or 'top level'}: {len(chosen)}/{len(rels)}")
    expected = {r: sums[r] for r in picked}
    for name in ("DATASET.json", "checksums.md5"):
        expected[name] = md5_file(folder / name)
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        listing = Path(tmp) / "files.txt"
        listing.write_text("\n".join(expected) + "\n", encoding="utf-8")
        subprocess.run(
            ["rclone", "copy", remote, f"{tmp}/down", "--files-from", str(listing)],
            check=True,
        )
        for rel, digest in expected.items():
            got = Path(tmp, "down", rel)
            if not got.is_file() or md5_file(got) != digest:
                print(f"  {'missing' if not got.is_file() else 'different'}: {rel}")
                bad += 1
    print(
        f"remote-check: {len(expected) - bad}/{len(expected)} files downloaded, decrypted "
        f"and identical ({', '.join(summary)}; + DATASET.json, checksums.md5)"
    )
    return bad


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    s = sub.add_parser("source")
    s.add_argument("folder", type=Path)
    s.add_argument("source", type=Path, help="original download (images/ maps onto it)")
    s.add_argument("--prefix", default="images/")
    s.add_argument("--workers", type=int, default=16)
    m = sub.add_parser("manifest")
    m.add_argument("folder", type=Path)
    m.add_argument("manifest", type=Path, help=".md5 written by fetch_archive.py")
    m.add_argument("--prefix", default="images/")
    r = sub.add_parser("remote")
    r.add_argument("folder", type=Path)
    r.add_argument("remote", help="e.g. b2crypt:datasets/padchest-gr")
    r.add_argument("--sample", type=int, default=25)
    r.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.mode == "source":
        bad = check_source(args.folder, args.source, args.prefix, args.workers)
    elif args.mode == "manifest":
        bad = check_manifest(args.folder, args.manifest, args.prefix)
    else:
        bad = check_remote(args.folder, args.remote, args.sample, args.seed)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
