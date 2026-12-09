"""Token-level absorption on report words (run on the GPU box).

Feature absorption (Chanin et al., 2024, "A is for Absorption"): an SAE has a latent for a
general concept (words starting with "s"), but on some specific tokens ("short") that
latent stays silent and a token-specific latent, whose decoder points along the general
direction, carries the concept instead. Interpretations built on the general latent then
miss those tokens without warning.

The sample-level version in ``analyze_saes.py`` (max over a study) cannot see this: the
latent picked for a finding fires somewhere in nearly every study, so it is never silent.
Here every report token is one example, as in the original paper:

* parent concept = a word category (finding term, anatomy term, laterality, negation);
* children = the individual words of the category ("effusion", "cardiomegaly", ...);
* dense probe: logistic regression on the model's residual stream (train split), which
  gives the concept direction and tells which eval tokens the model encodes as the concept;
* main latents: the fewest top latents (k = 1, 2 or 4, ranked on train by mean
  difference, latents that fire on more than half of the negative tokens excluded)
  within 0.01 eval AUROC of the best;
* on eval tokens of the category that the dense probe recognises: *miss* = every main
  latent is silent; *absorbed* = missed and latents aligned with the concept direction
  (cosine >= 0.1, main latents excluded) carry >= 40% of the projection onto it.

Reported per category and per child word, with the latents that absorb most often. Also
reports the k-sparse probing AUROC per category at the token level (k = 1..16)::

    python examples/token_absorption.py runs/openi llm.17 --saes runs/openi/compare/*/* \
        --gemma-scope runs/openi/gemma-scope-2/resid_post/layer_17_width_16k_l0_*
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoTokenizer

import sextante
from sextante.features import absorption, fit_logistic, rank_latents
from sextante.features.probing import _score
from sextante.sae import SAE

CATEGORIES = {
    "finding": """effusion effusions pneumothorax cardiomegaly atelectasis opacity opacities
        consolidation consolidations edema nodule nodules granuloma granulomas scoliosis
        emphysema pneumonia fracture fractures infiltrate infiltrates calcified calcification
        calcifications hyperinflation hyperinflated scarring thickening tortuous osteophytes
        deformity hernia kyphosis spondylosis atherosclerotic""",
    "anatomy": """lung lungs heart cardiac mediastinal mediastinum pleural diaphragm
        hemidiaphragm hemidiaphragms spine thoracic ribs rib aorta aortic hilar costophrenic
        pulmonary bony osseous vasculature chest trachea""",
    "laterality": "left right bilateral bilaterally",
    "negation": "no without not negative",
}
KS = (1, 2, 4, 8, 16)


def report_rows(store, point: str, start_turn: int):
    """Activations, words and sample index of the report tokens (after the model turn)."""
    rows = store.load(point)
    text = ~rows.is_image
    acts, tok, pos, smp = (
        rows.acts[text],
        rows.token_id[text],
        rows.position[text],
        rows.sample_idx[text],
    )
    keep = torch.zeros(len(tok), dtype=torch.bool)
    for s in smp.unique().tolist():
        idx = (smp == s).nonzero(as_tuple=True)[0]
        idx = idx[pos[idx].argsort()]
        turns = (tok[idx] == start_turn).nonzero(as_tuple=True)[0]
        if len(turns):  # skip "<start_of_turn>", "model", "\n"
            keep[idx[turns[-1] + 3 :]] = True
    return acts[keep], tok[keep], smp[keep]


def encode(sae: SAE, x: torch.Tensor, device: str, chunk: int = 8192) -> torch.Tensor:
    out = []
    with torch.no_grad():
        for i in range(0, len(x), chunk):
            out.append(sae.encode(x[i : i + chunk].to(device).float()).cpu())
    return torch.cat(out)


def auroc_k(tr, ytr, ev, yev, cols) -> float:
    probe = fit_logistic(tr[:, cols], ytr)
    return _score(probe.logits(ev[:, cols]), yev)[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run", type=Path, help="folder with acts-train/ and acts-eval/")
    parser.add_argument("point")
    parser.add_argument("--saes", nargs="*", default=[], help="SAE folders (cfg.json)")
    parser.add_argument("--gemma-scope", nargs="*", default=[])
    parser.add_argument("--model", default="google/medgemma-4b-it")
    parser.add_argument("--max-train", type=int, default=80_000)
    parser.add_argument("--min-child", type=int, default=15)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    sextante.get_logger()
    sextante.seed_everything(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    start_turn = tokenizer.convert_tokens_to_ids("<start_of_turn>")
    vocab = {c: {w for w in ws.split()} for c, ws in CATEGORIES.items()}

    split = {}
    for name in ("train", "eval"):
        acts, tok, smp = report_rows(
            sextante.ActivationStore(args.run / f"acts-{name}"), args.point, start_turn
        )
        words = [t.lstrip("▁").lower() for t in tokenizer.convert_ids_to_tokens(tok.tolist())]
        split[name] = {"acts": acts.float(), "words": words, "sample": smp}
        print(f"{name}: {len(words)} report tokens")

    # subsample train: every category token plus random others
    tr = split["train"]
    in_any = torch.tensor([any(w in v for v in vocab.values()) for w in tr["words"]])
    other = (~in_any).nonzero(as_tuple=True)[0]
    other = other[torch.randperm(len(other))[: max(0, args.max_train - int(in_any.sum()))]]
    sel = torch.cat([in_any.nonzero(as_tuple=True)[0], other]).sort().values
    tr = {"acts": tr["acts"][sel], "words": [tr["words"][i] for i in sel.tolist()]}
    ev = split["eval"]

    concepts = {}
    for c, words in vocab.items():
        ytr = torch.tensor([w in words for w in tr["words"]])
        yev = torch.tensor([w in words for w in ev["words"]])
        counts = Counter(w for w in ev["words"] if w in words)
        children = {w: n for w, n in counts.most_common() if n >= args.min_child}
        probe = fit_logistic(tr["acts"], ytr)
        logits = probe.logits(ev["acts"])
        auc = _score(logits, yev)[0]
        concepts[c] = {
            "ytr": ytr,
            "yev": yev,
            "direction": probe.direction,
            "logits": logits,
            "children": children,
            "dense_auroc": auc,
            "recognised": float((logits[yev] > 0).float().mean()),
        }
        print(
            f"{c}: {int(ytr.sum())} train / {int(yev.sum())} eval tokens, dense AUROC "
            f"{auc:.3f}, children {children}"
        )

    saes = {f"{Path(f).parent.name}:{Path(f).name}": Path(f) for f in args.saes}
    saes |= {f"gemma-scope:{Path(g).name}": Path(g) for g in args.gemma_scope}
    result = {
        "point": args.point,
        "categories": {c: sorted(v) for c, v in vocab.items()},
        "dense": {
            c: {k: v for k, v in info.items() if k in ("dense_auroc", "recognised", "children")}
            for c, info in concepts.items()
        },
        "saes": {},
    }
    for name, folder in saes.items():
        gs = name.startswith("gemma-scope:")
        sae = (SAE.from_gemma_scope if gs else SAE.load)(folder, device=device)
        a_tr = encode(sae, tr["acts"], device)
        a_ev = encode(sae, ev["acts"], device)
        dec = sae.W_dec.detach().float().cpu()
        result["saes"][name] = {}
        for c, info in concepts.items():
            ytr, yev = info["ytr"], info["yev"]
            dense_lat = (a_tr[~ytr] > 0).float().mean(0) > 0.5
            order = rank_latents(a_tr, ytr)
            order = order[~dense_lat[order]][: max(KS)]
            sparse = {k: auroc_k(a_tr, ytr, a_ev, yev, order[:k]) for k in KS}
            best = max(sparse[k] for k in KS if k <= 4)
            k_main = next(k for k in KS if k <= 4 and sparse[k] >= best - 0.01)
            main = order[:k_main].tolist()
            res = absorption(a_ev, dec, info["direction"], yev, main, probe_scores=info["logits"])
            pos = res.positives
            per_word = {}
            for w in info["children"]:
                mask = torch.tensor([x == w for x in ev["words"]])
                keep = mask[pos]
                n = int(keep.sum())
                per_word[w] = {
                    "n": n,
                    "miss_rate": float(res.silent[keep].float().mean()) if n else None,
                    "absorption_rate": float(res.absorbed[keep].float().mean()) if n else None,
                }
            result["saes"][name][c] = res.as_dict() | {
                "k_main": k_main,
                "sparse_auroc": sparse,
                "words": per_word,
            }
        line = "  ".join(
            f"{c} k1 {v['sparse_auroc'][1]:.3f} miss {v['miss_rate']:.3f} abs "
            f"{v['absorption_rate']:.3f}"
            for c, v in result["saes"][name].items()
        )
        print(f"{name:<42} {line}", flush=True)
        del sae, a_tr, a_ev
        if device == "cuda":
            torch.cuda.empty_cache()

    out = args.out or args.run / "analysis" / f"token_absorption-{args.point}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
