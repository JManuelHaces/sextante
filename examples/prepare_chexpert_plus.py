"""Download a subset of CheXpert Plus from Redivis and write the JSONL that
``extract_medgemma.py`` reads.

Needs data access on Redivis (AIMI membership + the Stanford research use agreement)
and an API token with the Data, Metadata and Overview scopes::

    export REDIVIS_API_TOKEN=...
    uv run --group data --with redivis python examples/prepare_chexpert_plus.py \
        data/chexpert-plus --n 20000

One frontal image per patient (its first study with findings or impression), sampled
with a fixed seed. Images are resized to ``--size`` px on the long side and saved as
JPEG on the way in (the PNGs are ~3 MB each). Writes ``chexpert_plus.jsonl`` plus a
train/eval split (every tenth study held out). Metadata kept for artifact analysis:
``sex``, ``age`` (in decades), ``race``, ``insurance``, ``ap_pa``.

The data stay on the machine that runs this; the research use agreement does not allow
redistributing them.
"""

from __future__ import annotations

import argparse
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

DATASET = "chexpert_plus:5yyj"
ORG = "aimi"
COLUMNS = [
    "path_to_image",
    "frontal_lateral",
    "ap_pa",
    "deid_patient_id",
    "patient_report_date_order",
    "section_findings",
    "section_impression",
    "age",
    "sex",
    "race",
    "insurance_type",
]


def clean(value) -> str:
    if value is None:
        return ""
    text = " ".join(str(value).split())
    return "" if text.lower() in ("nan", "none", "<na>", "nat") else text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--n", type=int, default=20000, help="patients / images")
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if "REDIVIS_API_TOKEN" not in os.environ:
        raise SystemExit("Set REDIVIS_API_TOKEN")

    import redivis
    from PIL import Image

    ds = redivis.organization(ORG).dataset(DATASET)
    reports = ds.table("df_chexpert_plus_240401").to_pandas_dataframe(variables=COLUMNS)
    reports = reports[reports["frontal_lateral"] == "Frontal"]
    has_text = reports["section_findings"].map(clean).ne("") | reports["section_impression"].map(
        clean
    ).ne("")
    reports = reports[has_text].sort_values(["deid_patient_id", "patient_report_date_order"])
    first = reports.groupby("deid_patient_id", sort=False).head(1)
    chosen = first.sample(n=min(args.n, len(first)), random_state=args.seed)

    png_table = ds.table("PNG_train")
    available = set(png_table.to_pandas_dataframe(variables=["file_name"])["file_name"])

    (args.out / "images").mkdir(parents=True, exist_ok=True)
    rows, jobs = [], {}
    for r in chosen.itertuples(index=False):
        png = r.path_to_image.removeprefix("train/").removesuffix(".jpg") + ".png"
        if png not in available:
            continue
        sid = r.path_to_image.removeprefix("train/").removesuffix(".jpg").replace("/", "_")
        image = f"images/{sid}.jpg"
        parts = []
        if clean(r.section_findings):
            parts.append(f"Findings: {clean(r.section_findings)}")
        if clean(r.section_impression):
            parts.append(f"Impression: {clean(r.section_impression)}")
        age = r.age if r.age == r.age else None  # NaN check
        rows.append(
            {
                "id": f"chexpert-plus-{sid}",
                "image": image,
                "report": " ".join(parts),
                "lang": "en",
                "hospital": "stanford",
                "sex": clean(r.sex),
                "age": f"{int(age) // 10 * 10}s" if age is not None else "",
                "race": clean(r.race),
                "insurance": clean(r.insurance_type),
                "ap_pa": clean(r.ap_pa),
            }
        )
        jobs[image] = png

    def fetch(image: str, file_name: str) -> str | None:
        target = args.out / image
        if target.exists():
            return None
        data = png_table.file(file_name).read()
        with Image.open(io.BytesIO(data)) as im:
            im = im.convert("L")
            im.thumbnail((args.size, args.size))
            im.save(target, format="JPEG", quality=90)
        return image

    done = failed = 0
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(fetch, img, name): img for img, name in jobs.items()}
        for future in as_completed(futures):
            try:
                future.result()
                done += 1
            except Exception as exc:  # keep going; report at the end
                failed += 1
                print(f"failed {futures[future]}: {type(exc).__name__}: {exc}")
            if done and done % 500 == 0:
                print(f"{done}/{len(jobs)} images")

    rows = [r for r in rows if (args.out / r["image"]).exists()]
    splits = {
        "chexpert_plus.jsonl": rows,
        "chexpert_plus_train.jsonl": [r for i, r in enumerate(rows) if i % 10],
        "chexpert_plus_eval.jsonl": rows[::10],
    }
    for name, subset in splits.items():
        with open(args.out / name, "w", encoding="utf-8") as fh:
            for r in subset:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} studies ({failed} failed downloads) -> {args.out}/chexpert_plus.jsonl")


if __name__ == "__main__":
    main()
