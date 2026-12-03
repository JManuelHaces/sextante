"""Build the PadChest-GR dataset folder: original PNGs + paired EN/ES reports.

PadChest-GR (BIMCV, research use agreement required) has 4,555 studies whose report
sentences come in English and Spanish, each finding with boxes on the image. Download
the split archive (``Padchest_GR_files/PadChest_GR.zip.001`` ... ``.037``) plus
``grounded_reports_20240819.json`` and ``master_table.csv.zip``, then::

    python examples/prepare_padchest_gr.py raw/padchest-gr meta/ data/padchest-gr

Writes ``images/<ImageID>`` (the original PNGs, byte for byte), ``padchest_gr.jsonl``
(one row per study: both reports, findings with boxes, provenance: MD5, size, bit depth
and value range of the original) and ``padchest_gr_pairs.jsonl`` (two rows per study,
``lang`` en/es, same ``image``, for ``sextante.transfer.pair_samples``). Models read the
originals through ``cxr_images.load_for_model``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from cxr_images import describe  # noqa: E402
from progress import Progress  # noqa: E402

HOSPITAL = "san-juan-alicante"


def extract(parts: Path, dest: Path) -> None:
    if dest.exists() and any(dest.rglob("*.png")):
        return
    first = sorted(parts.glob("PadChest_GR.zip.001"))
    if not first:
        raise SystemExit(f"No PadChest_GR.zip.001 in {parts}")
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(["7z", "x", "-y", f"-o{dest}", str(first[0])], check=True)


def place(job: tuple[str, str, str]) -> tuple[str, dict]:
    """Copy the original byte for byte and describe it."""
    src, dst, image_id = job
    data = Path(src).read_bytes()
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    Path(dst).write_bytes(data)
    return image_id, describe(data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("parts", type=Path, help="folder with PadChest_GR.zip.001 ...")
    parser.add_argument("meta", type=Path, help="folder with the json and master table")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None, help="first N studies (test batch)")
    args = parser.parse_args()

    extracted = args.parts / "extracted"
    extract(args.parts, extracted)
    pngs = {p.name: p for p in extracted.rglob("*.png")}
    studies = json.loads((args.meta / "grounded_reports_20240819.json").read_text())
    studies = studies[: args.limit]
    import pandas as pd

    with zipfile.ZipFile(args.meta / "master_table.csv.zip") as z:
        master = pd.read_csv(z.open("master_table.csv"))
    info = master.drop_duplicates("ImageID").set_index("ImageID")

    args.out.mkdir(parents=True, exist_ok=True)
    missing = [s["ImageID"] for s in studies if s["ImageID"] not in pngs]
    print(f"{len(studies)} studies, {len(pngs)} PNGs extracted, {len(missing)} missing")
    jobs = [
        (str(pngs[s["ImageID"]]), str(args.out / "images" / s["ImageID"]), s["ImageID"])
        for s in studies
        if s["ImageID"] in pngs
    ]
    provenance = {}
    bar = Progress(len(jobs), "images")
    with ProcessPoolExecutor(args.workers) as pool:
        for image_id, prov in pool.map(place, jobs, chunksize=8):
            provenance[image_id] = prov
            bar.update()

    rows, pairs = [], []
    for s in studies:
        image_id = s["ImageID"]
        if image_id not in provenance:
            continue
        meta = info.loc[image_id] if image_id in info.index else None
        common = {
            "study": s["StudyID"],
            "image": f"images/{image_id}",
            "hospital": HOSPITAL,
            "split": None if meta is None else str(meta["split"]),
            "sex": None if meta is None else str(meta["PatientSex_DICOM"]),
            "age": None if meta is None else int(meta["PatientAge"]),
            "labels": sorted({lab for f in s["findings"] for lab in f.get("labels", [])}),
            "normal": not any(f.get("abnormal") for f in s["findings"]),
            "source_file": image_id,
            **provenance[image_id],
        }
        report = {
            lang: " ".join(f[f"sentence_{lang}"] for f in s["findings"]) for lang in ("en", "es")
        }
        rows.append(
            {
                "id": f"padchest-gr-{s['StudyID']}",
                **common,
                "report_en": report["en"],
                "report_es": report["es"],
                "findings": s["findings"],
            }
        )
        for lang in ("en", "es"):
            pairs.append(
                {
                    "id": f"padchest-gr-{s['StudyID']}-{lang}",
                    **common,
                    "report": report[lang],
                    "lang": lang,
                }
            )

    for name, data in (("padchest_gr.jsonl", rows), ("padchest_gr_pairs.jsonl", pairs)):
        with open(args.out / name, "w", encoding="utf-8") as fh:
            for r in data:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"{len(rows)} studies -> {args.out}")


if __name__ == "__main__":
    main()
