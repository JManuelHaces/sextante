"""Download the Indiana University chest X-ray collection (Open-I) and write a JSONL that
``extract_medgemma.py`` reads.

Source: the Hugging Face copy ``ykumards/open-i`` (3,851 studies, frontal + lateral JPEG,
findings, impression, MeSH and "Problems" labels; licence CC BY-ND 4.0). Reports are
de-identified with ``XXXX`` placeholders, kept as they are.

Usage::

    uv run --group data python examples/prepare_openi.py data/openi

Writes ``data/openi/images/<uid>.jpg`` (frontal view) and ``data/openi/openi.jsonl``, one
line per study with a report, plus ``openi_train.jsonl`` / ``openi_eval.jsonl`` (every
tenth study held out)::

    {"id": "openi-1", "image": "images/1.jpg", "report": "Findings: ... Impression: ...",
     "lang": "en", "normal": false, "problems": "Cardiomegaly;Pulmonary Artery",
     "has_cardiomegaly": true, ...}

``has_<problem>`` flags cover the ``--top`` most frequent problems, for use as
``feature_table`` targets.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

REPO = "ykumards/open-i"


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def clean(value) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text in ("None", "NoneType", "None.") else text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--top", type=int, default=15, help="problems turned into flags")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    files = sorted(
        f for f in HfApi().list_repo_files(REPO, repo_type="dataset") if f.endswith(".parquet")
    )
    (args.out / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for name in files:
        local = hf_hub_download(REPO, name, repo_type="dataset")
        table = pq.read_table(local)
        for r in table.to_pylist():
            findings, impression = clean(r["findings"]), clean(r["impression"])
            if not (findings or impression) or not r["img_frontal"]:
                continue
            parts = []
            if findings:
                parts.append(f"Findings: {findings}")
            if impression:
                parts.append(f"Impression: {impression}")
            image = f"images/{r['uid']}.jpg"
            (args.out / image).write_bytes(r["img_frontal"])
            problems = [p.strip() for p in clean(r["Problems"]).split(";") if p.strip()]
            rows.append(
                {
                    "id": f"openi-{r['uid']}",
                    "image": image,
                    "report": " ".join(parts),
                    "lang": "en",
                    "normal": problems == ["normal"],
                    "problems": ";".join(problems),
                    "mesh": clean(r["MeSH"]),
                    "indication": clean(r["indication"]),
                    "_problems": problems,
                }
            )
            if args.limit and len(rows) >= args.limit:
                break
        if args.limit and len(rows) >= args.limit:
            break

    counts = Counter(p for r in rows for p in r["_problems"] if p != "normal")
    top = [p for p, _ in counts.most_common(args.top)]
    for r in rows:
        present = set(r.pop("_problems"))
        r |= {f"has_{slug(p)}": p in present for p in top}
    splits = {
        "openi.jsonl": rows,
        "openi_train.jsonl": [r for i, r in enumerate(rows) if i % 10],
        "openi_eval.jsonl": rows[::10],
    }
    for name, subset in splits.items():
        with open(args.out / name, "w", encoding="utf-8") as fh:
            for r in subset:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(
        f"{len(rows)} studies -> {args.out}/openi.jsonl (train {len(rows) - len(rows[::10])}, "
        f"eval {len(rows[::10])})"
    )
    print("flags:", ", ".join(f"{p} ({counts[p]})" for p in top))


if __name__ == "__main__":
    main()
