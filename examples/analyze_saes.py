"""Sparse probing and absorption for every SAE of a comparison run (run on the GPU box).

For each SAE folder under ``<run>/compare`` (any folder with ``cfg.json``) and each Gemma
Scope folder given with ``--gemma-scope``:

1. scan the train and eval stores (image rows and text rows separately) and save the
   scans under ``<run>/analysis/<name>/scan-<rows>``;
2. sparse probes (k = 1, 2, 4, 8, 16 latents, 5-fold cross-validation) for every
   ``has_*`` flag and ``normal`` in the samples;
3. absorption for parent/child findings taken from the MeSH terms (``Pleural Effusion``
   and ``Pleural Effusion/bilateral``): rate overall, on the child's samples and on the
   parent's other samples.

The dense ceiling (a logistic probe on the model's mean-pooled activations) is computed
once per label and row type. Writes ``<run>/analysis/probing.json`` and
``absorption.json``::

    python examples/analyze_saes.py runs/openi llm.17 \
        --gemma-scope runs/openi/gemma-scope-2/resid_post/layer_17_width_16k_l0_*

Note on text rows: the report is in the input (teacher forcing), so text-row probes can
read the finding's words. Image rows answer whether the finding is visible to the model
before any report token.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

import sextante
from sextante.features import (
    FeatureScan,
    absorption,
    cross_validated_probe,
    fit_logistic,
    scan_features,
    sparse_probing,
    stratified_folds,
)
from sextante.sae import SAE
from sextante.transfer import pooled_activations

KS = (1, 2, 4, 8, 16)
ROWS = ("image", "text")
_X: torch.Tensor | None = None  # per-sample activations shared with forked workers


def _probe(y: torch.Tensor):
    torch.set_num_threads(1)
    return sparse_probing(_X, y, KS)


def probe_all(x: torch.Tensor, ys: dict) -> dict:
    """sparse_probing for every label, in parallel processes (forked, sharing ``x``)."""
    global _X
    _X = x
    ctx = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(min(len(ys), 48), mp_context=ctx) as pool:
        return dict(zip(ys, pool.map(_probe, ys.values()), strict=True))


def parent_child_pairs(samples: list[dict], min_child: int, lo: float, hi: float) -> list:
    """(parent, child) MeSH pairs where the child covers between lo and hi of the parent."""
    parent, child = Counter(), Counter()
    for s in samples:
        terms = {m.strip() for m in s.get("mesh_major", [])}
        parent.update({t.split("/")[0].strip() for t in terms})
        child.update({"/".join(p.strip() for p in t.split("/")[:2]) for t in terms if "/" in t})
    pairs = []
    for c, n in child.items():
        p = c.split("/")[0]
        if n >= min_child and lo <= n / parent[p] <= hi:
            pairs.append((p, c))
    return sorted(pairs, key=lambda pc: -child[pc[1]])


def has_term(samples: list[dict], term: str) -> torch.Tensor:
    def hit(s: dict) -> bool:
        return any(
            "/".join(p.strip() for p in m.split("/")[: term.count("/") + 1]) == term
            for m in s.get("mesh_major", [])
        )

    return torch.tensor([hit(s) for s in samples])


def out_of_fold_logits(x: torch.Tensor, y: torch.Tensor, folds: int = 5) -> torch.Tensor:
    fold = stratified_folds(y, folds)
    out = torch.empty(len(y), dtype=torch.float64)
    for f in range(folds):
        probe = fit_logistic(x[fold != f], y[fold != f])
        out[fold == f] = probe.logits(x[fold == f])
    return out


def main_latents(res, tol: float = 0.01) -> list[int]:
    """Fewest latents (1, 2 or 4) within ``tol`` AUROC of the best of them."""
    small = [k for k in res.ks if k <= 4]
    best = max(res.scores[k].auroc for k in small)
    k = next(k for k in small if res.scores[k].auroc >= best - tol)
    return res.latents[:k]


def scan_both(stores, sae: SAE, point: str, rows: str, out: Path) -> FeatureScan:
    if (out / "scan.json").exists():
        return FeatureScan.load(out)
    scans = [scan_features(s, sae, point, rows=rows) for s in stores]
    first = scans[0]
    merged = FeatureScan(
        point=point,
        sample_max=torch.cat([s.sample_max for s in scans]),
        fire_count=sum(s.fire_count for s in scans),
        act_sum=sum(s.act_sum for s in scans),
        image_act_sum=sum(s.image_act_sum for s in scans),
        image_fire_count=sum(s.image_fire_count for s in scans),
        n_rows=sum(s.n_rows for s in scans),
        n_image_rows=sum(s.n_image_rows for s in scans),
        info=first.info | {"stores": [str(s.path) for s in stores]},
    )
    merged.save(out)
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run", type=Path, help="folder with acts-train/, acts-eval/, compare/")
    parser.add_argument("point")
    parser.add_argument("--gemma-scope", nargs="*", default=[])
    parser.add_argument("--min-positives", type=int, default=20)
    parser.add_argument("--min-child", type=int, default=30)
    parser.add_argument("--rows", nargs="+", default=list(ROWS), choices=ROWS)
    args = parser.parse_args()

    sextante.get_logger()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    stores = [sextante.ActivationStore(args.run / f"acts-{s}") for s in ("train", "eval")]
    samples = [m for s in stores for m in s.samples]
    out = args.run / "analysis"
    out.mkdir(parents=True, exist_ok=True)

    labels = {
        k: torch.tensor([bool(s.get(k)) for s in samples])
        for k in sorted(samples[0])
        if k.startswith("has_") or k == "normal"
    }
    labels = {
        k: y for k, y in labels.items() if min(int(y.sum()), int((~y).sum())) >= args.min_positives
    }
    pairs = [
        (p, c)
        for p, c in parent_child_pairs(samples, args.min_child, 0.15, 0.85)
        if min(int(has_term(samples, p).sum()), int((~has_term(samples, p)).sum()))
        >= max(args.min_positives, 5)
    ]
    print(f"{len(samples)} samples, labels: {list(labels)}\nparent/child pairs: {pairs}")

    pooled = {
        r: torch.cat([pooled_activations(s, args.point, rows=r) for s in stores]) for r in args.rows
    }
    dense = {
        r: {k: cross_validated_probe(pooled[r], y).as_dict() for k, y in labels.items()}
        for r in args.rows
    }
    concepts = {}
    for p, c in pairs:
        y = has_term(samples, p)
        concepts[p] = {
            "child": c,
            "y": y,
            "child_mask": has_term(samples, c),
            **{
                r: {
                    "direction": fit_logistic(pooled[r], y).direction,
                    "logits": out_of_fold_logits(pooled[r], y),
                }
                for r in args.rows
            },
        }

    saes = {
        f.parent.relative_to(args.run / "compare").as_posix().replace("/", ":"): f.parent
        for f in sorted((args.run / "compare").rglob("cfg.json"))
    }
    saes |= {f"gemma-scope:{Path(g).name}": Path(g) for g in args.gemma_scope}
    probing = {"dense": dense, "saes": {}}
    absorb = {"pairs": pairs, "saes": {}}
    for name, folder in saes.items():
        sae = (
            SAE.from_gemma_scope(folder, device=device)
            if name.startswith("gemma-scope:")
            else SAE.load(folder, device=device)
        )
        probing["saes"][name], absorb["saes"][name] = {}, {}
        for r in args.rows:
            scan = scan_both(
                stores, sae, args.point, r, out / name.replace(":", "__") / f"scan-{r}"
            )
            x = scan.sample_max
            jobs = {("label", k): y for k, y in labels.items()}
            jobs |= {("parent", p): info["y"] for p, info in concepts.items()}
            probes = probe_all(x, jobs)
            probing["saes"][name][r] = {k: probes[("label", k)].as_dict() for k in labels}
            absorb["saes"][name][r] = {}
            for p, info in concepts.items():
                main = main_latents(probes[("parent", p)])
                res = absorption(
                    x,
                    sae.W_dec.detach().cpu(),
                    info[r]["direction"],
                    info["y"],
                    main,
                    probe_scores=info[r]["logits"],
                )
                child_rate, n_child = res.rate_on(info["child_mask"])
                other_rate, n_other = res.rate_on(info["y"] & ~info["child_mask"])
                absorb["saes"][name][r][p] = res.as_dict() | {
                    "child": info["child"],
                    "child_rate": child_rate,
                    "n_child": n_child,
                    "other_rate": other_rate,
                    "n_other": n_other,
                }
        print(f"{name}: done")
        del sae
        torch.cuda.empty_cache() if device == "cuda" else None

    (out / "probing.json").write_text(json.dumps(probing, indent=1))
    (out / "absorption.json").write_text(json.dumps(absorb, indent=1))
    print(f"\n{'SAE':<48}" + "".join(f"{'k=1 ' + r:>12}{'abs ' + r:>11}" for r in args.rows))
    for name in saes:
        line = f"{name:<48}"
        for r in args.rows:
            k1 = [v["scores"]["1"]["auroc"] for v in probing["saes"][name][r].values()]
            ab = [v["absorption_rate"] for v in absorb["saes"][name][r].values()]
            line += f"{sum(k1) / len(k1):>12.3f}{sum(ab) / max(len(ab), 1):>11.3f}"
        print(line)
    print(f"wrote {out / 'probing.json'} and {out / 'absorption.json'}")


if __name__ == "__main__":
    main()
