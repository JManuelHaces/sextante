"""Write PadChest-GR train/eval JSONLs for extraction with the report in one language.

Same studies, order, fields and ``has_*`` flags as run 2 (``examples/run2.sh``,
``padchest_gr``): labels with at least 40 studies, train = train + validation, eval =
test. Only ``report`` changes (``report_en`` or ``report_es``), so the English and the
Spanish activation stores align sample by sample::

    python examples/prepare_gr_lang.py runs/padchest-gr/data es   # gr_{train,eval}_es.jsonl
    python examples/prepare_gr_lang.py runs/padchest-gr/data en   # gr_{train,eval}.jsonl

The extraction prompt stays the English default of ``extract_medgemma.py`` for both
languages; only the teacher-forced answer (the report) changes.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

FIELDS = ("id", "study", "image", "split", "sex", "age", "labels", "normal")
FIELDS += ("source_min", "source_max")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("root", type=Path, help="folder with padchest_gr.jsonl")
    parser.add_argument("lang", choices=["en", "es"])
    parser.add_argument("--min-studies", type=int, default=40)
    args = parser.parse_args()

    with open(args.root / "padchest_gr.jsonl") as fh:
        rows = [json.loads(line) for line in fh]
    count = Counter(lab for r in rows for lab in r["labels"])
    keep = sorted(lab for lab, n in count.items() if n >= args.min_studies)
    suffix = "" if args.lang == "en" else f"_{args.lang}"
    for split, names in (("train", ("train", "validation")), ("eval", ("test",))):
        n = 0
        with open(args.root / f"gr_{split}{suffix}.jsonl", "w") as fh:
            for r in rows:
                if r["split"] not in names:
                    continue
                out = {k: r[k] for k in FIELDS}
                out["report"] = r[f"report_{args.lang}"]
                out |= {"has_" + lab.replace(" ", "_"): lab in r["labels"] for lab in keep}
                fh.write(json.dumps(out) + "\n")
                n += 1
        print(f"gr_{split}{suffix}.jsonl: {n} studies")
    print(f"{len(keep)} labels with >= {args.min_studies} studies")


if __name__ == "__main__":
    main()
