"""Download a ``.tar.gz`` with parallel range requests and extract it while it streams.

The archive never touches the disk (an 80 GB archive plus its extracted files would not
fit), yet everything stays verifiable:

- each member's MD5 is computed from the bytes coming out of the archive, before they are
  written, into ``<manifest>.md5`` (``md5sum`` format, paths relative to the archive);
- the gzip CRC-32 and length are checked at the end of the stream (Python raises if they
  do not match), and the number of bytes received must equal the server's
  ``Content-Length``;
- ``<manifest>.json`` records URL, size, ``Last-Modified``, ``ETag``, the archive's MD5
  and the download time.

``verify_stored.py manifest`` later compares the stored files with the manifest::

    python examples/fetch_archive.py https://openi.nlm.nih.gov/imgs/collections/NLMCXR_png.tgz \
        data/openi/png --manifest data/openi/meta/archives/NLMCXR_png.tgz

``--limit-files N`` stops after N files (test batch; the archive MD5 is then partial).
Only regular files are extracted; absolute paths, ``..`` and links are refused.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import sys
import tarfile
import time
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).parent))
from progress import Progress  # noqa: E402

UA = {"User-Agent": "sextante-dataset-fetch"}


def head(url: str) -> dict:
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers=UA)) as r:
        return {k.lower(): v for k, v in r.headers.items()}


def fetch_range(url: str, start: int, end: int, retries: int = 40) -> bytes:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status != 206:
                    raise OSError(f"expected 206, got {r.status}")
                data = r.read()
            if len(data) != end - start + 1:
                raise OSError(f"short read {len(data)} of {end - start + 1}")
            return data
        except Exception as exc:  # noqa: BLE001
            if attempt == retries - 1:
                raise
            wait = min(60, 2**attempt)
            print(f"range {start}-{end}: {exc}; retry in {wait}s", flush=True)
            time.sleep(wait)
    raise AssertionError


class RangeStream(io.RawIOBase):
    """The archive's bytes in order, fetched ``connections`` ranges at a time."""

    def __init__(self, url: str, size: int, chunk: int, connections: int) -> None:
        self.url, self.size, self.chunk = url, size, chunk
        self.pool = ThreadPoolExecutor(connections)
        self.pending: deque = deque()
        self.next_start = 0
        self.md5 = hashlib.md5()
        self.received = 0
        self.view = memoryview(b"")
        self.bar = Progress(
            -(-size // chunk), f"download {Path(url).name} ({chunk >> 20} MB parts)"
        )
        for _ in range(connections + 2):
            self._submit()

    def _submit(self) -> None:
        if self.next_start < self.size:
            end = min(self.next_start + self.chunk, self.size) - 1
            self.pending.append(self.pool.submit(fetch_range, self.url, self.next_start, end))
            self.next_start = end + 1

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        while not len(self.view):
            if not self.pending:
                return 0
            data = self.pending.popleft().result()
            self._submit()
            self.md5.update(data)
            self.received += len(data)
            self.view = memoryview(data)
            self.bar.update()
        n = min(len(b), len(self.view))
        b[:n] = self.view[:n]
        self.view = self.view[n:]
        return n

    def close(self) -> None:
        for f in self.pending:
            f.cancel()
        self.pool.shutdown(wait=False, cancel_futures=True)
        super().close()


def safe_path(name: str, strip: int) -> PurePosixPath | None:
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"unsafe member path {name!r}")
    parts = p.parts[strip:]
    return PurePosixPath(*parts) if parts else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("url")
    parser.add_argument("dest", type=Path)
    parser.add_argument("--manifest", type=Path, required=True, help="writes .md5 and .json")
    parser.add_argument("--strip", type=int, default=0, help="leading path parts to drop")
    parser.add_argument("--connections", type=int, default=16)
    parser.add_argument("--chunk-mb", type=int, default=16)
    parser.add_argument("--limit-files", type=int, default=None)
    parser.add_argument("--expect-bytes", type=int, default=None, help="known archive size")
    args = parser.parse_args()

    info = head(args.url)
    if info.get("content-type", "").startswith("text/"):
        raise SystemExit(
            f"{args.url} answered {info.get('content-type')} instead of the archive "
            f"(error page; the server may be blocking this machine for now)"
        )
    size = int(info["content-length"])
    if args.expect_bytes is not None and size != args.expect_bytes:
        raise SystemExit(f"server announces {size} bytes, expected {args.expect_bytes}")
    args.dest.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    print(f"{args.url}: {size / 1e9:.2f} GB, Last-Modified {info.get('last-modified')}", flush=True)

    raw = RangeStream(args.url, size, args.chunk_mb << 20, args.connections)
    gz = gzip.GzipFile(fileobj=io.BufferedReader(raw, 1 << 20))
    lines, n_files, n_bytes, skipped = [], 0, 0, []
    partial = False
    with tarfile.open(fileobj=gz, mode="r|") as tar:
        for member in tar:
            rel = safe_path(member.name, args.strip)
            if member.isdir() or rel is None:
                continue
            if not member.isfile():
                skipped.append(member.name)
                continue
            src = tar.extractfile(member)
            out = args.dest / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            h = hashlib.md5()
            with open(out, "wb") as fh:
                while block := src.read(1 << 20):
                    h.update(block)
                    fh.write(block)
            lines.append(f"{h.hexdigest()}  {rel.as_posix()}")
            n_files += 1
            n_bytes += member.size
            if args.limit_files and n_files >= args.limit_files:
                partial = True
                break
    if not partial:
        while gz.read(1 << 20):  # rest of the gzip stream: CRC-32 and length checked at EOF
            pass
        while raw.read(1 << 20):
            pass
        if raw.received != size:
            raise SystemExit(f"received {raw.received} bytes, server announced {size}")
    raw.close()

    args.manifest.with_suffix(args.manifest.suffix + ".md5").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    record = {
        "url": args.url,
        "content_length": size,
        "last_modified": info.get("last-modified"),
        "etag": info.get("etag"),
        "archive_md5": None if partial else raw.md5.hexdigest(),
        "gzip_crc_checked": not partial,
        "partial": partial,
        "fetched_at": started,
        "files": n_files,
        "file_bytes": n_bytes,
        "skipped_non_regular": skipped,
        "strip": args.strip,
    }
    args.manifest.with_suffix(args.manifest.suffix + ".json").write_text(
        json.dumps(record, indent=2), encoding="utf-8"
    )
    state = (
        "PARTIAL (test batch)" if partial else f"archive MD5 {record['archive_md5']}, gzip CRC ok"
    )
    print(f"{n_files} files, {n_bytes / 1e9:.2f} GB -> {args.dest}; {state}", flush=True)


if __name__ == "__main__":
    main()
