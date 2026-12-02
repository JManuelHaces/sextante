"""Export features for clinicians to annotate, then score the answers they send back.

Usage::

    # 1. pick features (here: from inspect_features.py output) and write the package
    uv run python examples/validation_package.py export out/medgemma-cxr out/sae-llm17 \
        out/inspect/scan out/pkg-01 --features-csv out/inspect/features.csv --top 40 \
        --tokenizer google/medgemma-4b-it --image-root data --language es

    # 2. send out/pkg-01/index.html to each annotator (NOT key.json); collect the
    #    answers-*.json files they download into one folder, then:
    uv run python examples/validation_package.py evaluate out/pkg-01 out/answers-01

``export`` reads explanations from an ``explanation`` column of the features CSV when
present (``inspect_features.py --autointerp`` writes it). ``evaluate`` prints agreement
per question and writes ``summary.csv`` (one row per feature) and ``agreement.json`` to
``<package>/results``.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import sextante
from sextante.features import FeatureScan
from sextante.sae import SAE
from sextante.validation import (
    ValidationPackage,
    export_package,
    feature_summary,
    load_annotations,
    summarize,
)


def choose_features(path: Path, top: int, labels: list[str], rank_by: str) -> tuple[list, dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["label"] in labels]
    rows.sort(key=lambda r: -float(r[rank_by] or 0))
    rows = rows[:top]
    explanations = {int(r["feature"]): r["explanation"] for r in rows if r.get("explanation")}
    return [int(r["feature"]) for r in rows], explanations


def export(args: argparse.Namespace) -> None:
    store = sextante.ActivationStore(args.store)
    sae = SAE.load(args.sae, device=args.device).eval()
    scan = FeatureScan.load(args.scan)
    if args.features:
        features, explanations = args.features, {}
    else:
        features, explanations = choose_features(
            args.features_csv, args.top, args.labels, args.rank_by
        )
    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    pkg = export_package(
        store,
        sae,
        scan,
        features,
        args.out,
        tokenizer=tokenizer,
        image_root=args.image_root,
        explanations=explanations or None,
        language=args.language,
        n_examples=args.examples,
        n_detect=args.detect,
        show_meta=args.show_meta,
        text_key=args.text_key,
        seed=args.seed,
        overwrite=args.overwrite,
    )
    print(f"package {pkg.package_id}: {len(pkg.codes)} features -> {args.out / 'index.html'}")
    print(f"keep {args.out / 'key.json'} to yourself; it holds the answers")


def evaluate(args: argparse.Namespace) -> None:
    pkg = ValidationPackage.load(args.package)
    ann = load_annotations(*args.answers)
    print(f"{len(ann.annotators)} annotators: {', '.join(ann.annotators)}")
    report = summarize(ann, pkg, n_boot=args.boot)
    for qid, res in report["agreement"].items():
        if "error" in res:
            print(f"  {qid}: {res['error']}")
            continue
        lo, hi = res.get("alpha_ci", (float("nan"), float("nan")))
        print(
            f"  {qid:<18} alpha {res['krippendorff_alpha']:.3f} [{lo:.3f}, {hi:.3f}]"
            f"  fleiss {res['fleiss_kappa']:.3f}  agreement {res['percent_agreement']:.1%}"
            f"  ({res['n_items']} items)"
        )
    if report["human_detection"] is not None:
        print(f"  human detection (balanced accuracy): {report['human_detection']:.3f}")

    out = args.out or args.package / "results"
    out.mkdir(parents=True, exist_ok=True)
    rows = feature_summary(ann, pkg)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    for res in report["agreement"].values():
        if "pairwise_kappa" in res:
            res["pairwise_kappa"] = {" vs ".join(k): v for k, v in res["pairwise_kappa"].items()}
    (out / "agreement.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"wrote {out / 'summary.csv'} and {out / 'agreement.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("export", help="write an annotation package")
    p.add_argument("store")
    p.add_argument("sae")
    p.add_argument("scan", help="scan/ directory written by inspect_features.py")
    p.add_argument("out", type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--features", type=int, nargs="+")
    group.add_argument("--features-csv", type=Path, help="features.csv from inspect_features")
    p.add_argument("--top", type=int, default=40)
    p.add_argument(
        "--labels",
        nargs="+",
        default=["", "domain", "corpus-artifact"],
        help="feature_table labels to include ('' = unlabelled)",
    )
    p.add_argument("--rank-by", default="sample_frequency")
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--image-root", type=Path, default=None)
    p.add_argument("--language", default="en", choices=["en", "es"])
    p.add_argument("--examples", type=int, default=6)
    p.add_argument("--detect", type=int, default=6)
    p.add_argument("--show-meta", nargs="*", default=[])
    p.add_argument("--text-key", default=None, help="metadata key with the report text")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=export)

    p = sub.add_parser("evaluate", help="score returned answers")
    p.add_argument("package", type=Path)
    p.add_argument("answers", type=Path, nargs="+", help="answer files or folders")
    p.add_argument("--out", type=Path, default=None, help="default: <package>/results")
    p.add_argument("--boot", type=int, default=1000)
    p.set_defaults(func=evaluate)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
