"""English vs Spanish reports on PadChest-GR: do the SAE latents carry over? (GPU box).

PadChest-GR has every report in English and Spanish (same study, same image). Two
activation stores at the same point, extracted with ``extract_medgemma.py`` from the
same studies in the same order (``examples/prepare_gr_lang.py``), differ only in the
teacher-forced report. The SAEs were trained on English (Open-I) reports; Gemma Scope 2
on Gemma's multilingual pretraining data. Only report tokens are used (after the last
``<start_of_turn>model``), so the image and prompt rows, identical in both stores, do
not dilute the comparison. For every SAE:

a. ``recon``: explained variance and L0 on English vs Spanish report tokens.
b. ``probe``: per ``has_*`` label, a k-latent logistic probe on the per-study max over
   report tokens (latents ranked by mean difference on train, fitted on train, scored
   on eval): within English, within Spanish, and across (``en_es``: chosen and fitted on
   English, scored on Spanish; ``es_en`` the reverse), k = 1, 2, 4, 8, 16.
c. ``overlap``: per label, Jaccard of the top-1/5/16 latents chosen in each language and
   the rank in the Spanish order of the English top latent.
d. ``words``: translation pairs at the token level (effusion/derrame, left/izquierdo or
   izquierda, ...). A word is a run of tokens that starts at a "▁" piece; it is matched
   after lowercasing and stripping accents, and represented by its *last* token (the
   model has read the whole word there; ``--word-token first`` or ``all`` to change).
   Per pair: top latents in each language (mean difference on train tokens, latents
   firing on more than half of the other tokens excluded), whether the top latent is the
   same, Jaccard of the top 5, and the single-latent AUROC of each language's top latent
   on eval tokens of both languages, with its firing rate on the word vs other tokens.

Dense baselines without an SAE: (b/d) a logistic probe on the per-study mean of report
tokens, within and across languages; (d) the difference-of-means direction of each word
(AUROC within and across, and the cosine between the English and Spanish directions).

    python examples/en_es_transfer.py runs/padchest-gr runs/padchest-gr-es llm.17 \
        --saes runs/openi/compare-llm.17/k64/topk ... \
        --gemma-scope runs/gemma-scope-2/resid_post/layer_17_width_16k_l0_medium

Writes ``<ES_RUN>/analysis/en_es-<point>.json``.
"""

from __future__ import annotations

import argparse
import json
import unicodedata
from pathlib import Path

import torch

import sextante
from sextante.features import fit_logistic, rank_latents
from sextante.features.probing import _score
from sextante.sae import SAE

KS = (1, 2, 4, 8, 16)
LANGS = ("en", "es")
# concept: (English words, Spanish words), matched without accents
PAIRS = {
    "effusion": ("effusion effusions", "derrame derrames"),
    "cardiomegaly": ("cardiomegaly", "cardiomegalia"),
    "pacemaker": ("pacemaker pacemakers", "marcapasos"),
    "nodule": ("nodule nodules", "nodulo nodulos"),
    "atelectasis": ("atelectasis atelectases", "atelectasia atelectasias"),
    "fracture": ("fracture fractures", "fractura fracturas"),
    "scoliosis": ("scoliosis", "escoliosis"),
    "kyphosis": ("kyphosis", "cifosis"),
    "hernia": ("hernia", "hernia"),
    "thickening": ("thickening", "engrosamiento"),
    "infiltrate": ("infiltrate infiltrates", "infiltrado infiltrados"),
    "granuloma": ("granuloma granulomas", "granuloma granulomas"),
    "elongation": ("elongation", "elongacion"),
    "spondylosis": ("spondylosis", "espondilosis"),
    "catheter": ("catheter catheters", "cateter cateteres"),
    "pneumothorax": ("pneumothorax", "neumotorax"),
    "pleural": ("pleural", "pleural pleurales"),
    "lung": ("lung lungs pulmonary", "pulmonar pulmonares"),
    "aortic": ("aortic", "aortico aortica"),
    "left": ("left", "izquierdo izquierda"),
    "right": ("right", "derecho derecha"),
    "bilateral": ("bilateral", "bilateral bilaterales"),
    "negation": ("no without", "sin no ni"),
}


def normalize(word: str) -> str:
    word = unicodedata.normalize("NFD", word.lower())
    return "".join(c for c in word if c.isalpha() and unicodedata.category(c) != "Mn")


def report_tokens(store, point: str, start_turn: int):
    """Report rows (after the last ``<start_of_turn>`` + 3) sorted by (sample, position)."""
    rows = store.load(point)
    text = ~rows.is_image
    acts, tok, pos, smp = (
        rows.acts[text],
        rows.token_id[text],
        rows.position[text],
        rows.sample_idx[text],
    )
    order = torch.argsort(smp.long() * 10_000_000 + pos.long())
    acts, tok, smp = acts[order], tok[order], smp[order]
    keep = torch.zeros(len(tok), dtype=torch.bool)
    bounds = torch.searchsorted(smp, torch.unique_consecutive(smp))
    ends = torch.cat([bounds[1:], torch.tensor([len(smp)])])
    for a, b in zip(bounds.tolist(), ends.tolist(), strict=True):
        turns = (tok[a:b] == start_turn).nonzero(as_tuple=True)[0]
        if len(turns):  # skip "<start_of_turn>", "model", "\n"
            keep[a + int(turns[-1]) + 3 : b] = True
    return acts[keep], tok[keep], smp[keep]


def word_labels(pieces: list[str], smp: torch.Tensor, vocab: list[set[str]], mode: str):
    """[n_tokens, n_pairs] bool: the token stands for a word of the pair, and the mean
    number of tokens per word (punctuation excluded)."""
    n = len(pieces)
    alpha = [any(c.isalpha() for c in p) for p in pieces]
    sample = smp.tolist()
    start = [True] * n
    for i in range(1, n):
        start[i] = (
            pieces[i].startswith("▁")
            or not alpha[i]
            or not alpha[i - 1]
            or sample[i] != sample[i - 1]
        )
    labels = torch.zeros(n, len(vocab), dtype=torch.bool)
    n_words = n_word_tokens = 0
    i = 0
    while i < n:
        j = i + 1
        while j < n and not start[j]:
            j += 1
        word = normalize("".join(pieces[i:j]).replace("▁", ""))
        if word:
            n_words += 1
            n_word_tokens += j - i
            cols = [c for c, v in enumerate(vocab) if word in v]
            if cols:
                idx = {"first": [i], "last": [j - 1], "all": list(range(i, j))}[mode]
                for c in cols:
                    labels[idx, c] = True
        i = j
    return labels, n_word_tokens / max(n_words, 1)


def load_lang(path: Path, point: str, tokenizer, start_turn: int, vocab, mode: str) -> dict:
    out = {}
    for split in ("train", "eval"):
        store = sextante.ActivationStore(path / f"acts-{split}")
        acts, tok, smp = report_tokens(store, point, start_turn)
        pieces = tokenizer.convert_ids_to_tokens(tok.tolist())
        labels, per_word = word_labels(pieces, smp, vocab, mode)
        n = len(store.samples)
        mean = torch.zeros(n, acts.shape[1])
        mean.index_add_(0, smp.long(), acts.float())
        mean /= torch.bincount(smp.long(), minlength=n).clamp_min(1)[:, None]
        out[split] = {
            "acts": acts,
            "smp": smp.long(),
            "labels": labels,
            "samples": store.samples,
            "mean": mean,
            "tokens_per_word": per_word,
        }
        print(f"{path.name} {split}: {len(tok)} report tokens, {per_word:.2f} tokens/word")
    return out


def total_sq(x: torch.Tensor, chunk: int = 65536) -> float:
    mean = x.float().mean(0)
    return sum(
        float(((x[i : i + chunk].float() - mean) ** 2).sum()) for i in range(0, len(x), chunk)
    )


def auc(scores: torch.Tensor, y: torch.Tensor) -> float | None:
    if y.all() or not y.any():
        return None
    return _score(scores.double(), y)[0]


@torch.no_grad()
def encode_pass(sae: SAE, d: dict, device: str, cols: torch.Tensor | None, chunk: int = 8192):
    """Stream the tokens of one language/split through the SAE."""
    x_all, smp, lab = d["acts"], d["smp"], d["labels"].float()
    n_s = len(d["samples"])
    smax = torch.zeros(n_s, sae.d_sae, device=device)
    pos_sum = torch.zeros(lab.shape[1], sae.d_sae, device=device, dtype=torch.float64)
    pos_fire = torch.zeros_like(pos_sum)
    tot_sum = torch.zeros(sae.d_sae, device=device, dtype=torch.float64)
    tot_fire = torch.zeros_like(tot_sum)
    sse = l0 = 0.0
    gathered = []
    for i in range(0, len(x_all), chunk):
        x = x_all[i : i + chunk].to(device).float()
        lat = sae.encode(x)
        sse += float(((x - sae.decode(lat)) ** 2).sum())
        fire = (lat > 0).double()
        l0 += float(fire.sum())
        s = smp[i : i + chunk].to(device)
        smax.scatter_reduce_(0, s[:, None].expand_as(lat), lat, "amax")
        lb = lab[i : i + chunk].to(device).double()
        pos_sum += lb.T @ lat.double()
        pos_fire += lb.T @ fire
        tot_sum += lat.double().sum(0)
        tot_fire += fire.sum(0)
        if cols is not None:
            gathered.append(lat[:, cols.to(device)].cpu())
    n = len(x_all)
    return {
        "sse": sse,
        "l0": l0 / max(n, 1),
        "smax": smax.cpu(),
        "pos_sum": pos_sum.cpu(),
        "pos_fire": pos_fire.cpu(),
        "tot_sum": tot_sum.cpu(),
        "tot_fire": tot_fire.cpu(),
        "n_pos": lab.sum(0),
        "n": n,
        "gathered": torch.cat(gathered) if gathered else None,
    }


def word_order(p: dict, c: int, top: int = 16) -> torch.Tensor:
    """Latents for pair ``c`` by mean difference, dense latents excluded."""
    n_pos = float(p["n_pos"][c])
    n_neg = p["n"] - n_pos
    if n_pos < 1 or n_neg < 1:
        return torch.empty(0, dtype=torch.long)
    diff = p["pos_sum"][c] / n_pos - (p["tot_sum"] - p["pos_sum"][c]) / n_neg
    dense = (p["tot_fire"] - p["pos_fire"][c]) / n_neg > 0.5
    diff[dense] = float("-inf")
    return diff.argsort(descending=True)[:top]


def label_matrix(samples: list[dict], labels: list[str]) -> torch.Tensor:
    return torch.tensor([[bool(s.get(lab)) for lab in labels] for s in samples])


def probe_auc(xtr, ytr, xev, yev) -> float | None:
    if yev.all() or not yev.any():
        return None
    probe = fit_logistic(xtr, ytr)
    return _score(probe.logits(xev), yev)[0]


def jaccard(a: list[int], b: list[int]) -> float:
    return len(set(a) & set(b)) / max(len(set(a) | set(b)), 1)


def analyse_sae(sae, data, labels, ys, pair_names, device, min_pos_tokens):
    # train passes first: they pick the word latents gathered on eval
    tr = {lang: encode_pass(sae, data[lang]["train"], device, None) for lang in LANGS}
    orders = {lang: [word_order(tr[lang], c) for c in range(len(pair_names))] for lang in LANGS}
    cols = torch.unique(
        torch.cat(
            [o[:5] for lang in LANGS for o in orders[lang]] + [torch.zeros(1, dtype=torch.long)]
        )
    )
    ev = {lang: encode_pass(sae, data[lang]["eval"], device, cols) for lang in LANGS}
    where = {int(c): i for i, c in enumerate(cols.tolist())}
    out = {"recon": {}, "probe": {}, "overlap": {}, "words": {}}

    for lang in LANGS:
        sse = tr[lang]["sse"] + ev[lang]["sse"]
        n = tr[lang]["n"] + ev[lang]["n"]
        out["recon"][lang] = {
            "explained_variance": 1 - sse / data[lang]["total_sq"],
            "l0": (tr[lang]["l0"] * tr[lang]["n"] + ev[lang]["l0"] * ev[lang]["n"]) / n,
        }

    # b, c: per-study max over report tokens
    for j, lab in enumerate(labels):
        ytr, yev = ys["train"][:, j], ys["eval"][:, j]
        order = {lang: rank_latents(tr[lang]["smax"], ytr) for lang in LANGS}
        res = {}
        for k in KS:
            res[k] = {}
            for a in LANGS:
                c = order[a][:k]
                probe = fit_logistic(tr[a]["smax"][:, c], ytr)
                for b in LANGS:
                    res[k][f"{a}_{b}"] = _score(probe.logits(ev[b]["smax"][:, c]), yev)[0]
        out["probe"][lab] = res
        en, es = order["en"].tolist(), order["es"].tolist()
        out["overlap"][lab] = {f"jaccard@{k}": jaccard(en[:k], es[:k]) for k in (1, 5, 16)} | {
            "rank_in_es_of_en_top": int(es.index(en[0])),
            "en_top": en[:5],
            "es_top": es[:5],
        }

    # d: words
    for c, name in enumerate(pair_names):
        n_ev = {lang: int(ev[lang]["n_pos"][c]) for lang in LANGS}
        if min(n_ev.values()) < min_pos_tokens or not all(len(orders[lang][c]) for lang in LANGS):
            continue
        top = {lang: orders[lang][c][:5].tolist() for lang in LANGS}
        r = {"en_top": top["en"], "es_top": top["es"], "n_eval": n_ev}
        r["same_top1"] = top["en"][0] == top["es"][0]
        r["jaccard@5"] = jaccard(top["en"], top["es"])
        for a in LANGS:
            g = where[top[a][0]]
            for b in LANGS:
                y = data[b]["eval"]["labels"][:, c]
                v = ev[b]["gathered"][:, g]
                r[f"auroc_{a}_latent_on_{b}"] = auc(v, y)
                r[f"fire_{a}_latent_{b}_word"] = float((v[y] > 0).float().mean())
                r[f"fire_{a}_latent_{b}_other"] = float((v[~y] > 0).float().mean())
        out["words"][name] = r
    return out


def summary(res: dict) -> dict:
    s = {f"ev_{lang}": res["recon"][lang]["explained_variance"] for lang in LANGS}
    s |= {f"l0_{lang}": res["recon"][lang]["l0"] for lang in LANGS}
    for k in (1, 16):
        for key in ("en_en", "es_es", "en_es", "es_en"):
            v = [r[k][key] for r in res["probe"].values()]
            s[f"probe_k{k}_{key}"] = sum(v) / max(len(v), 1)
    s["label_jaccard@5"] = sum(o["jaccard@5"] for o in res["overlap"].values()) / max(
        len(res["overlap"]), 1
    )
    w = res["words"].values()
    s["words_same_top1"] = sum(r["same_top1"] for r in w) / max(len(w), 1)
    for key in ("auroc_en_latent_on_en", "auroc_en_latent_on_es", "auroc_es_latent_on_es"):
        v = [r[key] for r in w if r[key] is not None]
        s[key] = sum(v) / max(len(v), 1)
    return s


def run(
    en: Path,
    es: Path,
    point: str,
    saes: dict,
    tokenizer,
    *,
    device: str,
    mode: str,
    min_pos_tokens: int,
    min_pos_studies: int,
) -> dict:
    start_turn = tokenizer.convert_tokens_to_ids("<start_of_turn>")
    pair_names = list(PAIRS)
    vocab = {lang: [set(PAIRS[p][i].split()) for p in pair_names] for i, lang in enumerate(LANGS)}
    data = {
        lang: load_lang(path, point, tokenizer, start_turn, vocab[lang], mode)
        for lang, path in (("en", en), ("es", es))
    }
    for split in ("train", "eval"):
        ids = [[s.get("id") for s in data[lang][split]["samples"]] for lang in LANGS]
        if ids[0] != ids[1]:
            raise ValueError(f"{split}: English and Spanish stores hold different samples")
    for lang in LANGS:
        data[lang]["total_sq"] = total_sq(
            torch.cat([data[lang]["train"]["acts"], data[lang]["eval"]["acts"]])
        )

    s_tr, s_ev = data["en"]["train"]["samples"], data["en"]["eval"]["samples"]
    names = sorted(k for k in s_tr[0] if k.startswith("has_"))
    ys = {"train": label_matrix(s_tr, names), "eval": label_matrix(s_ev, names)}
    ok = (ys["train"].sum(0) >= min_pos_studies) & (ys["eval"].sum(0) >= min_pos_studies)
    labels = [n for n, o in zip(names, ok.tolist(), strict=True) if o]
    ys = {k: v[:, ok] for k, v in ys.items()}
    print(f"{len(labels)} labels with >= {min_pos_studies} studies in train and eval")

    result = {
        "point": point,
        "word_token": mode,
        "pairs": {p: {"en": PAIRS[p][0].split(), "es": PAIRS[p][1].split()} for p in pair_names},
        "n_tokens": {
            lang: {s: len(data[lang][s]["acts"]) for s in ("train", "eval")} for lang in LANGS
        },
        "tokens_per_word": {lang: data[lang]["train"]["tokens_per_word"] for lang in LANGS},
        "word_counts": {
            lang: {
                p: {s: int(data[lang][s]["labels"][:, c].sum()) for s in ("train", "eval")}
                for c, p in enumerate(pair_names)
            }
            for lang in LANGS
        },
        "labels": labels,
        "dense": {"probe": {}, "words": {}},
        "saes": {},
    }

    # dense baselines
    mean = {lang: {s: data[lang][s]["mean"] for s in ("train", "eval")} for lang in LANGS}
    for j, lab in enumerate(labels):
        ytr, yev = ys["train"][:, j], ys["eval"][:, j]
        r = {}
        for a in LANGS:
            probe = fit_logistic(mean[a]["train"], ytr, max_iter=100)
            for b in LANGS:
                r[f"{a}_{b}"] = _score(probe.logits(mean[b]["eval"]), yev)[0]
        result["dense"]["probe"][lab] = r
    tot = {}
    for lang in LANGS:
        d = data[lang]["train"]["acts"]
        tot[lang] = sum(d[i : i + 65536].double().sum(0) for i in range(0, len(d), 65536))
    for c, p in enumerate(pair_names):
        dirs = {}
        for lang in LANGS:
            d, y = data[lang]["train"]["acts"], data[lang]["train"]["labels"][:, c]
            n_pos = int(y.sum())
            if n_pos < 1:
                break
            pos = d[y].double().sum(0)
            dirs[lang] = (pos / n_pos - (tot[lang] - pos) / (len(d) - n_pos)).float()
        if len(dirs) < 2:
            continue
        r = {
            "cosine_en_es": float(torch.nn.functional.cosine_similarity(dirs["en"], dirs["es"], 0))
        }
        for a in LANGS:
            for b in LANGS:
                ev = data[b]["eval"]
                r[f"auroc_{a}_on_{b}"] = auc(ev["acts"].float() @ dirs[a], ev["labels"][:, c])
        result["dense"]["words"][p] = r
    dp = result["dense"]["probe"].values()
    print(
        "dense probe (mean pooled): "
        + "  ".join(
            f"{k} {sum(r[k] for r in dp) / max(len(dp), 1):.3f}"
            for k in ("en_en", "es_es", "en_es", "es_en")
        )
    )

    hdr = f"{'sae':<44}{'EV en':>7}{'EV es':>7}{'L0 en':>7}{'L0 es':>7}"
    hdr += f"{'k1 en':>7}{'k1 es':>7}{'k1 en>es':>9}{'k16 en>es':>10}"
    hdr += f"{'J@5':>6}{'same1':>7}{'w en>es':>8}"
    print(hdr)
    for name, (folder, gs) in saes.items():
        sae = (SAE.from_gemma_scope if gs else SAE.load)(folder, device=device)
        res = analyse_sae(sae, data, labels, ys, pair_names, device, min_pos_tokens)
        res["summary"] = summary(res)
        result["saes"][name] = res
        s = res["summary"]
        print(
            f"{name:<44}{s['ev_en']:>7.3f}{s['ev_es']:>7.3f}{s['l0_en']:>7.1f}{s['l0_es']:>7.1f}"
            f"{s['probe_k1_en_en']:>7.3f}{s['probe_k1_es_es']:>7.3f}{s['probe_k1_en_es']:>9.3f}"
            f"{s['probe_k16_en_es']:>10.3f}{s['label_jaccard@5']:>6.2f}{s['words_same_top1']:>7.2f}"
            f"{s['auroc_en_latent_on_es']:>8.3f}",
            flush=True,
        )
        del sae
        if device == "cuda":
            torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("en_run", type=Path, help="folder with acts-train/ and acts-eval/ (EN)")
    parser.add_argument("es_run", type=Path, help="same for the Spanish reports")
    parser.add_argument("point")
    parser.add_argument("--saes", nargs="*", default=[], help="SAE folders (cfg.json)")
    parser.add_argument("--gemma-scope", nargs="*", default=[])
    parser.add_argument("--model", default="google/medgemma-4b-it")
    parser.add_argument("--word-token", choices=["last", "first", "all"], default="last")
    parser.add_argument("--min-pos-tokens", type=int, default=10)
    parser.add_argument("--min-pos-studies", type=int, default=10)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    sextante.get_logger()
    sextante.seed_everything(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    saes = {f"{Path(f).parent.name}:{Path(f).name}": (Path(f), False) for f in args.saes}
    saes |= {f"gemma-scope:{Path(g).name}": (Path(g), True) for g in args.gemma_scope}
    result = run(
        args.en_run,
        args.es_run,
        args.point,
        saes,
        AutoTokenizer.from_pretrained(args.model),
        device=device,
        mode=args.word_token,
        min_pos_tokens=args.min_pos_tokens,
        min_pos_studies=args.min_pos_studies,
    )
    out = args.out or args.es_run / "analysis" / f"en_es-{args.point}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
