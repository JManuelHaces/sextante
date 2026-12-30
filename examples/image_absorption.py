"""Image-level absorption on PadChest-GR patches with radiologist boxes (run on the GPU box).

The token-level version (``token_absorption.py``) works on report words. Here every image
patch is one example: MedGemma sees the radiograph as 256 patches (a 16 x 16 grid over the
896 x 896 image) and PadChest-GR has radiologist boxes for most findings, so we know which
patches show the finding.

* patch labels for a concept C (one finding label, or a group of labels such as devices):
  positive = a patch of a study with C whose grid cell is covered >= 50% by a C box, or
  holds a box centre; negative = any patch of a study without C; the other patches of C
  studies (outside the boxes, or studies whose C finding has no box) are left out;
* concepts = labels with boxes in >= ``--min-studies`` train studies and
  ``--min-eval-studies`` eval studies, plus parent groups (``GROUPS``) whose children are
  their member labels (as words are the children of a category in the token version);
* dense probe: logistic regression on the residual stream of train patches (all positive
  patches up to ``--max-pos-train``, plus a random pool of ``--max-train`` patches as
  negatives) gives the concept direction and which eval patches the model encodes as C;
* main latents: the fewest top latents (k = 1, 2 or 4, ranked on train by mean
  difference, latents that fire on more than half of the negatives excluded) within 0.01
  eval AUROC of the best;
* on eval positives recognised by the dense probe: *miss* = every main latent is silent;
  *absorbed* = missed and latents aligned with the direction (cosine >= 0.1) carry >= 40%
  of the projection onto it (``sextante.features.absorption``); per child label too;
* localisation, on eval studies with C boxes: share of the main latents' activation mass
  inside the boxes against the boxes' share of the image (ratio > 1: the latent fires on
  the finding more than elsewhere), and pointing game (the latents' strongest patch lies
  in a box).

SAE names: ``<parent>:<arch>`` (``k64:topk``), prefixed by the grandparent folder when it
starts with "seed" (``seed1/k64:topk``); Gemma Scope: ``gemma-scope:<folder>``::

    python examples/image_absorption.py runs/padchest-gr llm.17 \
        --data runs/padchest-gr/data/padchest_gr.jsonl --saes runs/padchest-gr/compare/*/* \
        --gemma-scope runs/padchest-gr/gemma-scope-2/resid_post/layer_17_width_16k_l0_*

Writes ``RUN/analysis/image_absorption-<point>.json``.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

import sextante
from sextante.features import absorption, fit_logistic
from sextante.features.probing import LogisticProbe, _score
from sextante.sae import SAE

GRID = 16
N_PATCH = GRID * GRID
KS = (1, 2, 4, 8, 16)
# parent concepts: exact label names, or prefixes ending in "*"
GROUPS = {
    "devices": [
        "pacemaker",
        "dual chamber device",
        "single chamber device",
        "NSG tube",
        "endotracheal tube",
        "tracheostomy tube",
        "central venous catheter*",
        "electrical device",
        "catheter",
    ],
    "pleural": [
        "pleural effusion",
        "costophrenic angle blunting",
        "apical pleural thickening",
        "pleural thickening",
        "loculated pleural effusion",
    ],
    "lung opacities": [
        "consolidation",
        "atelectasis",
        "laminar atelectasis",
        "infiltrates",
        "alveolar pattern",
        "interstitial pattern",
        "nodule",
        "pulmonary mass",
        "increased density",
        "pseudonodule",
        "fibrotic band",
        "calcified granuloma",
        "granuloma",
    ],
    "aorta": [
        "aortic elongation",
        "aortic atheromatosis",
        "aortic button enlargement",
        "supra aortic elongation",
        "descendent aortic elongation",
    ],
    "spine and ribs": ["scoliosis", "vertebral degenerative changes", "callus rib fracture"],
}


def in_group(label: str, members: list[str]) -> bool:
    return any(label.startswith(m[:-1]) if m.endswith("*") else label == m for m in members)


def cell_mask(boxes: list[list[float]]) -> torch.Tensor:
    """``[256]`` bool: grid cells covered >= 50% by a box ``[x1, y1, x2, y2]`` (0-1), or
    holding a box centre. Raster order (row = y), as MedGemma's image tokens."""
    edges = torch.arange(GRID + 1, dtype=torch.float64) / GRID
    m = torch.zeros(GRID, GRID, dtype=torch.bool)
    for box in boxes:
        x1, y1, x2, y2 = (min(max(float(v), 0.0), 1.0) for v in box)
        ox = (torch.clamp(edges[1:], max=x2) - torch.clamp(edges[:-1], min=x1)).clamp_min(0)
        oy = (torch.clamp(edges[1:], max=y2) - torch.clamp(edges[:-1], min=y1)).clamp_min(0)
        m |= (oy[:, None] * ox[None, :]) * GRID * GRID >= 0.5
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        m[min(int(cy * GRID), GRID - 1), min(int(cx * GRID), GRID - 1)] = True
    return m.flatten()


def image_patches(store, point: str):
    """``(acts [n_studies * 256, d] bf16, study ids)`` with rows in grid order per study."""
    rows = store.load(point)
    img = rows.is_image
    acts, smp, pos = rows.acts[img], rows.sample_idx[img], rows.position[img]
    order = torch.argsort(smp * 1_000_000 + pos)
    acts, smp = acts[order], smp[order]
    counts = torch.bincount(smp, minlength=len(store.samples))
    good = counts == N_PATCH
    if not bool(good.all()):
        print(f"  {int((~good).sum())} studies without {N_PATCH} patches skipped")
        keep = good[smp]
        acts, smp = acts[keep], smp[keep]
    studies = smp[::N_PATCH]
    ids = [store.samples[i]["id"] for i in studies.tolist()]
    return acts, ids


class SparseRows:
    """Latent activations of many rows kept sparse (row-sorted COO), densified on demand."""

    def __init__(self, rows: torch.Tensor, cols: torch.Tensor, vals: torch.Tensor, n: int, d: int):
        order = torch.argsort(rows, stable=True)
        self.cols, self.vals, self.n, self.d = cols[order], vals[order], n, d
        self.crow = torch.searchsorted(rows[order], torch.arange(n + 1))

    def _gather(self, sel: torch.Tensor):
        start, end = self.crow[sel], self.crow[sel + 1]
        cnt = end - start
        row = torch.repeat_interleave(torch.arange(len(sel)), cnt)
        first = torch.repeat_interleave(start - (torch.cumsum(cnt, 0) - cnt), cnt)
        off = torch.arange(int(cnt.sum())) + first
        return row, self.cols[off], self.vals[off]

    def dense(self, sel: torch.Tensor, cols: torch.Tensor | None = None) -> torch.Tensor:
        row, c, v = self._gather(sel)
        if cols is None:
            out = torch.zeros(len(sel), self.d)
            out[row, c] = v
            return out
        lut = torch.full((self.d,), -1, dtype=torch.long)
        lut[cols] = torch.arange(len(cols))
        j = lut[c]
        k = j >= 0
        out = torch.zeros(len(sel), len(cols))
        out[row[k], j[k]] = v[k]
        return out

    def col_stats(self, sel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per latent: mean activation and firing rate over ``sel``."""
        _, c, v = self._gather(sel)
        total = torch.zeros(self.d, dtype=torch.float64).index_add_(0, c, v.double())
        fires = torch.bincount(c, minlength=self.d).double()
        n = max(len(sel), 1)
        return total / n, fires / n


@torch.no_grad()
def encode_sparse(sae: SAE, x: torch.Tensor, device: str, chunk: int = 8192) -> SparseRows:
    rows, cols, vals = [], [], []
    for i in range(0, len(x), chunk):
        a = sae.encode(x[i : i + chunk].to(device).float())
        nz = a.nonzero()
        vals.append(a[nz[:, 0], nz[:, 1]].float().cpu())
        rows.append(nz[:, 0].cpu() + i)
        cols.append(nz[:, 1].cpu())
    return SparseRows(torch.cat(rows), torch.cat(cols), torch.cat(vals), len(x), sae.cfg.d_sae)


def auroc_k(tr: torch.Tensor, ytr, ev: torch.Tensor, yev, k: int) -> float:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    probe = fit_logistic(tr[:, :k].to(dev), ytr.to(dev))
    return _score(probe.logits(ev[:, :k].to(dev)).cpu(), yev)[0]


def sae_name(folder: Path) -> str:
    name = f"{folder.parent.name}:{folder.name}"
    if folder.parent.parent.name.startswith("seed"):
        name = f"{folder.parent.parent.name}/{name}"
    return name


def nanmean(xs: list[float]) -> float | None:
    xs = [x for x in xs if not math.isnan(x)]
    return sum(xs) / len(xs) if xs else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run", type=Path, help="folder with acts-train/ and acts-eval/")
    parser.add_argument("point")
    parser.add_argument("--data", type=Path, required=True, help="padchest_gr.jsonl (boxes)")
    parser.add_argument("--saes", nargs="*", default=[], help="SAE folders (cfg.json)")
    parser.add_argument("--gemma-scope", nargs="*", default=[])
    parser.add_argument("--max-train", type=int, default=80_000, help="random negative pool")
    parser.add_argument("--max-pos-train", type=int, default=20_000, help="per concept")
    parser.add_argument("--max-eval-neg", type=int, default=60_000)
    parser.add_argument("--min-studies", type=int, default=25)
    parser.add_argument("--min-eval-studies", type=int, default=5)
    parser.add_argument("--min-child", type=int, default=30, help="eval patches per child")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--probe-cache",
        type=Path,
        default=None,
        help="dense probes per concept (default: image_probes-<point>.pt next to the output)",
    )
    args = parser.parse_args()

    sextante.get_logger()
    sextante.seed_everything(0)
    g = torch.Generator().manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # boxes per study and label
    boxes: dict[str, dict[str, list]] = {}
    labels: dict[str, set[str]] = {}
    with open(args.data, encoding="utf-8") as fh:
        records = [json.loads(line) for line in fh]
    for r in records:
        labels[r["id"]] = set(r.get("labels") or [])
        per = boxes.setdefault(r["id"], {})
        for f in r.get("findings") or []:
            for lab in f.get("labels") or []:
                labels[r["id"]].add(lab)
                if f.get("boxes"):
                    per.setdefault(lab, []).extend(f["boxes"])

    split = {}
    for name in ("train", "eval"):
        acts, ids = image_patches(sextante.ActivationStore(args.run / f"acts-{name}"), args.point)
        split[name] = {"acts": acts, "ids": ids}
        print(f"{name}: {len(ids)} studies, {len(acts)} patches")

    # concepts: single labels with enough boxed studies, then groups
    def boxed(ids, lab_set):
        return sum(any(lab in lab_set for lab in boxes.get(i, {})) for i in ids)

    all_labels = sorted({lab for per in boxes.values() for lab in per})
    concepts: dict[str, list[str]] = {}
    for lab in all_labels:
        concepts[lab] = [lab]
    for grp, members in GROUPS.items():
        kids = [lab for lab in all_labels if in_group(lab, members)]
        if len(kids) > 1:
            concepts[grp] = kids
    concepts = {
        c: m
        for c, m in concepts.items()
        if boxed(split["train"]["ids"], set(m)) >= args.min_studies
        and boxed(split["eval"]["ids"], set(m)) >= args.min_eval_studies
    }
    print(f"{len(concepts)} concepts: {list(concepts)}")

    def patch_labels(ids, members):
        """Per patch: positive, negative (bool [n_patches]); cell masks of positive studies."""
        m = set(members)
        n = len(ids)
        pos = torch.zeros(n, N_PATCH, dtype=torch.bool)
        neg = torch.zeros(n, N_PATCH, dtype=torch.bool)
        for s, i in enumerate(ids):
            if labels.get(i, set()) & m:
                b = [box for lab, bs in boxes.get(i, {}).items() if lab in m for box in bs]
                if b:
                    pos[s] = cell_mask(b)
            else:
                neg[s] = True
        return pos.flatten(), neg.flatten()

    def child_mask(ids, lab):
        out = torch.zeros(len(ids), N_PATCH, dtype=torch.bool)
        for s, i in enumerate(ids):
            if lab in boxes.get(i, {}):
                out[s] = cell_mask(boxes[i][lab])
        return out.flatten()

    # train rows: positives of every concept (capped) + a random pool for negatives
    tr_ids, ev_ids = split["train"]["ids"], split["eval"]["ids"]
    n_tr = len(tr_ids) * N_PATCH
    lab_tr, lab_ev = {}, {}
    pick = [torch.randperm(n_tr, generator=g)[: args.max_train]]
    for c, m in concepts.items():
        pos, neg = patch_labels(tr_ids, m)
        lab_tr[c] = (pos, neg)
        p = pos.nonzero(as_tuple=True)[0]
        pick.append(p[torch.randperm(len(p), generator=g)[: args.max_pos_train]])
        lab_ev[c] = patch_labels(ev_ids, m)
    tr_sel = torch.cat(pick).unique()
    x_tr = split["train"]["acts"][tr_sel].float()
    del split["train"]
    x_ev = split["eval"]["acts"]  # all eval patches (bf16), for maps and probes
    print(f"train subset {len(tr_sel)} patches; eval {len(x_ev)} patches")

    base = args.out.parent if args.out else args.run / "analysis"
    cache_path = args.probe_cache or base / f"image_probes-{args.point}.pt"
    cache = torch.load(cache_path) if Path(cache_path).exists() else {}
    n_cached = len(cache)
    info = {}
    for c, m in concepts.items():
        pos, neg = lab_tr[c]
        keep = pos[tr_sel] | neg[tr_sel]
        rows = keep.nonzero(as_tuple=True)[0]
        ytr = pos[tr_sel][rows]
        if c in cache:  # dense probes do not depend on the SAE: reuse them across runs
            probe = LogisticProbe(*(t.to(device) for t in cache[c]))
        else:
            probe = fit_logistic(x_tr[rows].to(device), ytr.to(device))
            cache[c] = tuple(t.cpu() for t in (probe.mean, probe.std, probe.weight, probe.bias))
        epos, eneg = lab_ev[c]
        ep = epos.nonzero(as_tuple=True)[0]
        en = eneg.nonzero(as_tuple=True)[0]
        en = en[torch.randperm(len(en), generator=g)[: args.max_eval_neg]]
        ev_rows = torch.cat([ep, en])
        yev = torch.cat([torch.ones(len(ep)), torch.zeros(len(en))]).bool()
        logits = torch.cat(
            [
                probe.logits(x_ev[ev_rows[i : i + 16384]].to(device).float()).cpu()
                for i in range(0, len(ev_rows), 16384)
            ]
        )
        auc = _score(logits, yev)[0]
        studies_ev = (epos.reshape(-1, N_PATCH).any(1)).nonzero(as_tuple=True)[0]
        children = {}
        if len(m) > 1:
            for lab in m:
                cm = child_mask(ev_ids, lab)[ep]
                if int(cm.sum()) >= args.min_child:
                    children[lab] = cm
        info[c] = {
            "members": m,
            "tr_rows": tr_sel[rows],  # global train patch index (for reference only)
            "tr_local": rows,
            "ytr": ytr,
            "direction": probe.direction.cpu(),
            "ev_rows": ev_rows,
            "yev": yev,
            "logits": logits,
            "studies_ev": studies_ev,
            "mask_ev": epos.reshape(-1, N_PATCH),
            "children": children,
            "dense_auroc": auc,
            "recognised": float((logits[yev] > 0).float().mean()),
        }
        print(
            f"{c}: {int(ytr.sum())} train / {len(ep)} eval positive patches "
            f"({len(studies_ev)} eval studies), dense AUROC {auc:.3f}, "
            f"recognised {info[c]['recognised']:.2f}, children {list(children)}",
            flush=True,
        )

    if len(cache) > n_cached:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(cache, cache_path)
        print(f"saved dense probes to {cache_path}")

    saes = {sae_name(Path(f)): (Path(f), False) for f in args.saes}
    saes |= {f"gemma-scope:{Path(f).name}": (Path(f), True) for f in args.gemma_scope}
    result = {
        "point": args.point,
        "cell_rule": "cell covered >= 50% by a box of the concept, or holding a box centre",
        "concepts": {
            c: {
                "members": v["members"],
                "n_train_pos": int(v["ytr"].sum()),
                "n_eval_pos": int(v["yev"].sum()),
                "n_eval_studies": len(v["studies_ev"]),
                "dense_auroc": v["dense_auroc"],
                "recognised": v["recognised"],
                "children": {lab: int(cm.sum()) for lab, cm in v["children"].items()},
            }
            for c, v in info.items()
        },
        "saes": {},
        "summary": {},
    }
    for name, (folder, gs) in saes.items():
        sae = (SAE.from_gemma_scope if gs else SAE.load)(folder, device=device)
        a_tr = encode_sparse(sae, x_tr, device)
        a_ev = encode_sparse(sae, x_ev, device)
        dec = sae.W_dec.detach().float().cpu()
        out = result["saes"][name] = {}
        for c, v in info.items():
            ytr, rows = v["ytr"], v["tr_local"]
            mean_p, _ = a_tr.col_stats(rows[ytr])
            mean_n, fire_n = a_tr.col_stats(rows[~ytr])
            diff = (mean_p - mean_n).masked_fill(fire_n > 0.5, float("-inf"))
            order = diff.argsort(descending=True)[: max(KS)]
            tr_k = a_tr.dense(rows, order)
            ev_k = a_ev.dense(v["ev_rows"], order)
            sparse = {k: auroc_k(tr_k, ytr, ev_k, v["yev"], k) for k in KS}
            best = max(sparse[k] for k in KS if k <= 4)
            k_main = next(k for k in KS if k <= 4 and sparse[k] >= best - 0.01)
            main = order[:k_main]
            # absorption on eval positives (rows ordered as ev_rows: positives first)
            n_pos = int(v["yev"].sum())
            pos_acts = a_ev.dense(v["ev_rows"][:n_pos])
            res = absorption(
                pos_acts,
                dec,
                v["direction"],
                torch.ones(n_pos, dtype=torch.bool),
                main.tolist(),
                probe_scores=v["logits"][:n_pos],
            )
            kids = {}
            for lab, cm in v["children"].items():
                keep = cm[res.positives]
                n = int(keep.sum())
                kids[lab] = {
                    "n": n,
                    "miss_rate": float(res.silent[keep].float().mean()) if n else None,
                    "absorption_rate": float(res.absorbed[keep].float().mean()) if n else None,
                }
            # localisation of the main latents on eval studies with boxes
            st = v["studies_ev"]
            patches = (st[:, None] * N_PATCH + torch.arange(N_PATCH)).flatten()
            amap = a_ev.dense(patches, main).sum(1).reshape(len(st), N_PATCH)
            mask = v["mask_ev"][st]
            mass = amap.sum(1)
            lit = mass > 0
            inside = ((amap * mask).sum(1) / mass.clamp_min(1e-12))[lit]
            area = mask.float().mean(1)[lit]
            hit = mask[lit].gather(1, amap[lit].argmax(1, keepdim=True)).squeeze(1)
            loc = {
                "n_studies": len(st),
                "silent_studies": float((~lit).float().mean()) if len(st) else None,
                "inside_mass": float(inside.mean()) if len(inside) else None,
                "box_area": float(area.mean()) if len(area) else None,
                "ratio": float(inside.mean() / area.mean()) if len(area) else None,
                "pointing": float(hit.float().mean()) if len(hit) else None,
            }
            out[c] = res.as_dict() | {
                "k_main": k_main,
                "sparse_auroc": sparse,
                "children": kids,
                "localisation": loc,
            }
        print(f"\n{name}")
        print(
            f"  {'concept':<34} {'k1':>6} {'k16':>6} {'miss':>6} {'abs':>6} "
            f"{'ratio':>6} {'point':>6}"
        )
        for c, r in out.items():
            loc = r["localisation"]
            print(
                f"  {c[:34]:<34} {r['sparse_auroc'][1]:6.3f} {r['sparse_auroc'][16]:6.3f} "
                f"{r['miss_rate']:6.3f} {r['absorption_rate']:6.3f} "
                f"{(loc['ratio'] or float('nan')):6.2f} {(loc['pointing'] or float('nan')):6.2f}",
                flush=True,
            )
        result["summary"][name] = {
            "mean_miss_rate": nanmean([r["miss_rate"] for r in out.values()]),
            "mean_absorption_rate": nanmean([r["absorption_rate"] for r in out.values()]),
            "mean_k1_auroc": nanmean([r["sparse_auroc"][1] for r in out.values()]),
            "mean_ratio": nanmean([r["localisation"]["ratio"] or math.nan for r in out.values()]),
            "mean_pointing": nanmean(
                [r["localisation"]["pointing"] or math.nan for r in out.values()]
            ),
        }
        del sae, a_tr, a_ev
        if device == "cuda":
            torch.cuda.empty_cache()

    out_path = args.out or args.run / "analysis" / f"image_absorption-{args.point}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=1))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
