"""Build the Open-I (Indiana University chest X-ray collection) dataset folder from the
official NLM archives, originals byte for byte.

Source: https://openi.nlm.nih.gov/ (``NLMCXR_dcm.tgz`` full-resolution DICOM,
``NLMCXR_png.tgz`` the 512 px PNGs most papers use, ``NLMCXR_reports.tgz`` 3,955 XML
reports; licence CC BY-NC-ND 4.0 as stated in every report). ``fetch_archive.py`` extracts
them into the folder first (see ``store_openi.sh``)::

    data/openi/images/<uid>/<uid>_IM-....dcm      DICOM originals
    data/openi/png/CXR<uid>_IM-....png            NLM PNGs
    data/openi/meta/ecgen-radiology/<uid>.xml     reports

then::

    python examples/prepare_openi.py data/openi

writes ``openi.jsonl`` (one row per study with a report and at least one DICOM; every
image with its DICOM provenance: size, bit depth, value range, photometric
interpretation, header view; ``image`` = the first image whose DICOM ViewPosition is PA/AP,
``png`` its NLM PNG) plus
``openi_train.jsonl`` / ``openi_eval.jsonl`` (every tenth study held out). Reports keep
the ``XXXX`` de-identification placeholders. ``problems`` and ``has_<problem>`` come from
the MeSH ``major`` terms (the part before ``/``), for ``feature_table`` targets.

Caution: ViewPosition is unreliable in this collection (lateral views are often tagged PA),
so ``view_dicom`` is the header value, not a verified frontal/lateral label. The JSONL is
cheap to regenerate from the stored originals once reliable view labels exist.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from cxr_images import describe_dicom, md5_bytes  # noqa: E402
from progress import Progress  # noqa: E402

FRONTAL = {"PA", "AP"}


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def text(node) -> str:
    value = "" if node is None or node.text is None else node.text.strip()
    return "" if value.lower() in ("", "none", "none.") else value


def parse_report(path: Path) -> dict:
    root = ET.parse(path).getroot()
    sections = {
        a.get("Label", "").lower(): text(a) for a in root.iter("AbstractText") if a.get("Label")
    }
    return {
        "uid": root.find("IUXRId").get("id"),
        "comparison": sections.get("comparison", ""),
        "indication": sections.get("indication", ""),
        "findings": sections.get("findings", ""),
        "impression": sections.get("impression", ""),
        "mesh_major": [text(m) for m in root.iter("major") if text(m)],
        "mesh_automatic": [text(m) for m in root.iter("automatic") if text(m)],
        "image_ids": [p.get("id") for p in root.iter("parentImage")],
        "license": text(root.find("licenseURL")),
    }


def describe_file(path: str) -> tuple[str, dict]:
    return path, describe_dicom(Path(path).read_bytes())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("root", type=Path, help="folder with images/, png/, meta/")
    parser.add_argument("--top", type=int, default=15, help="problems turned into flags")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    reports = [parse_report(p) for p in sorted((args.root / "meta").rglob("*.xml"))]
    # DICOMs live in images/<uid>/<uid>_IM-xxxx-xxxx.dcm; report image ids are usually
    # CXR<uid>_IM-xxxx-xxxx but not always (CXR1_1_IM-0001-3001), so match on the IM- part.
    dicoms = {
        (p.parent.name, "IM-" + p.stem.rsplit("_IM-", 1)[1]): p.relative_to(args.root).as_posix()
        for p in (args.root / "images").rglob("*.dcm")
    }
    studies, n_missing = [], 0
    for rep in reports:
        if not (rep["findings"] or rep["impression"]):
            continue
        images = []
        for image_id in rep["image_ids"]:
            dicom = dicoms.get((rep["uid"], "IM-" + image_id.rsplit("_IM-", 1)[1]))
            if dicom is None:
                n_missing += 1
                continue
            png = f"png/{image_id}.png"
            images.append({"dicom": dicom, "png": png if (args.root / png).is_file() else None})
        if images:
            studies.append((rep, images))
    print(
        f"{len(reports)} reports, {len(studies)} studies with text and DICOM, "
        f"{n_missing} referenced DICOMs not found"
    )

    paths = [str(args.root / im["dicom"]) for _, ims in studies for im in ims]
    provenance = {}
    bar = Progress(len(paths), "describe DICOM")
    with ProcessPoolExecutor(args.workers) as pool:
        for path, prov in pool.map(describe_file, paths, chunksize=8):
            provenance[Path(path).relative_to(args.root).as_posix()] = prov
            bar.update()

    rows = []
    for rep, images in studies:
        for im in images:
            im |= provenance[im["dicom"]]
            if im["png"]:
                im["png_md5"] = md5_bytes((args.root / im["png"]).read_bytes())
        frontal = [im for im in images if im["view_position"].upper() in FRONTAL]
        main_image = (frontal or images)[0]
        parts = [f"Findings: {rep['findings']}"] if rep["findings"] else []
        if rep["impression"]:
            parts.append(f"Impression: {rep['impression']}")
        problems = sorted({m.split("/")[0].strip() for m in rep["mesh_major"]})
        rows.append(
            {
                "id": f"openi-{rep['uid']}",
                "uid": rep["uid"],
                "image": main_image["dicom"],
                "png": main_image["png"],
                "view_dicom": main_image["view_position"] or None,
                "invert": main_image["photometric"] == "MONOCHROME1",
                **{k: main_image[k] for k in main_image if k.startswith("source_")},
                "report": " ".join(parts),
                "lang": "en",
                "findings": rep["findings"],
                "impression": rep["impression"],
                "indication": rep["indication"],
                "comparison": rep["comparison"],
                "normal": problems == ["normal"],
                "problems": ";".join(problems),
                "mesh_major": rep["mesh_major"],
                "mesh_automatic": rep["mesh_automatic"],
                "license": rep["license"],
                "images": images,
                "_problems": problems,
            }
        )

    counts = Counter(p for r in rows for p in r["_problems"] if p != "normal")
    top = [p for p, _ in counts.most_common(args.top)]
    for r in rows:
        present = set(r.pop("_problems"))
        r |= {f"has_{slug(p)}": p in present for p in top}
    splits = {
        "openi.jsonl": rows,
        "openi_train.jsonl": [r for i, r in enumerate(rows) if i % 10],
        "openi_eval.jsonl": [r for i, r in enumerate(rows) if i % 10 == 0],
    }
    for name, data in splits.items():
        with open(args.root / name, "w", encoding="utf-8") as fh:
            for r in data:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    views = Counter(r["view_dicom"] for r in rows)
    print(f"{len(rows)} studies -> {args.root}/openi.jsonl; ViewPosition: {dict(views)}")
    print("flags:", ", ".join(f"{p} ({counts[p]})" for p in top))


if __name__ == "__main__":
    main()
