"""Sanity check of Gemma Scope 2 reconstruction on plain text (run on the GPU box).

Our runs measured Gemma Scope 2 (layer 17, 16k) at 0.72-0.82 explained variance on
MedGemma activations, while PSF-Med (arXiv 2602.21428) reports FVU 0.54% for the same SAE
on MedGemma layer 17. This script measures, with the same hook point as our extraction
(``llm.17`` = output of decoder layer 17), on text only:

* models: Gemma 3 4B-it (what Gemma Scope 2 was trained on) and MedGemma 4B-it;
* texts: general English (wikitext-2 test paragraphs) and chest X-ray reports (Open-I);
* metrics, with and without the BOS token:
  - ``ev`` = 1 - SSE / sum ||x - mean(x)||^2   (ours: variance around the mean)
  - ``fvu_raw`` = SSE / sum ||x||^2             (relative to the raw second moment)
  - cosine(x, x_hat), L0.

::

    python examples/check_gemma_scope.py --gemma-scope runs/gemma-scope-2/resid_post/layer_17_* \
        --saes runs/openi/compare-llm.17/k64/topk --reports runs/openi/data/openi_eval.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForImageTextToText, AutoTokenizer

from sextante.adapters import resolve
from sextante.sae import SAE


def wikitext(n: int) -> list[str]:
    import pyarrow.parquet as pq

    path = hf_hub_download(
        "Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset"
    )
    texts = [t.strip() for t in pq.read_table(path).column("text").to_pylist()]
    return [t for t in texts if len(t) > 300 and not t.startswith("=")][:n]


def reports(path: Path, n: int) -> list[str]:
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return [r["report"] for r in rows if r.get("report")][:n]


@torch.no_grad()
def activations(model, tokenizer, point, texts, max_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Residual rows for every token and a mask that is True on the BOS position."""
    store: list[torch.Tensor] = []

    def hook(_m, _i, out):
        store.append((out[0] if isinstance(out, tuple) else out)[0].float().cpu())

    handle = point.module.register_forward_hook(hook)
    rows, bos = [], []
    try:
        for t in texts:
            ids = tokenizer(t, return_tensors="pt", truncation=True, max_length=max_len)
            store.clear()
            model(**{k: v.to(model.device) for k, v in ids.items()})
            a = store[0]
            rows.append(a)
            b = torch.zeros(len(a), dtype=torch.bool)
            b[0] = ids["input_ids"][0, 0].item() == tokenizer.bos_token_id
            bos.append(b)
    finally:
        handle.remove()
    return torch.cat(rows), torch.cat(bos)


@torch.no_grad()
def metrics(sae: SAE, x: torch.Tensor, device: str) -> dict:
    x_hat, l0 = [], []
    for i in range(0, len(x), 4096):
        out = sae(x[i : i + 4096].to(device))
        x_hat.append(out.x_hat.float().cpu())
        l0.append((out.latents > 0).sum(-1).float().cpu())
    x_hat, l0 = torch.cat(x_hat), torch.cat(l0)
    sse = (x - x_hat).pow(2).sum()
    return {
        "n": len(x),
        "ev": float(1 - sse / (x - x.mean(0)).pow(2).sum()),
        "fvu_raw": float(sse / x.pow(2).sum()),
        "cosine": float(torch.nn.functional.cosine_similarity(x, x_hat, dim=-1).mean()),
        "l0": float(l0.mean()),
        "mean_norm": float(x.norm(dim=-1).mean()),
        "norm_of_mean": float(x.mean(0).norm()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--models", nargs="+", default=["google/gemma-3-4b-it", "google/medgemma-4b-it"]
    )
    parser.add_argument("--point", default="llm.17")
    parser.add_argument("--gemma-scope", nargs="+", required=True)
    parser.add_argument("--saes", nargs="*", default=[])
    parser.add_argument("--reports", type=Path, default=None)
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--out", type=Path, default=Path("runs/check_gemma_scope.json"))
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    texts = {"wikitext": wikitext(args.n)}
    if args.reports:
        texts["reports"] = reports(args.reports, args.n)
    saes = {
        f"gemma-scope:{Path(g).name}": SAE.from_gemma_scope(g, device=device)
        for g in args.gemma_scope
    }
    saes |= {f"{Path(f).parent.name}:{Path(f).name}": SAE.load(f, device=device) for f in args.saes}

    result: dict = {"point": args.point, "models": {}}
    for name in args.models:
        tokenizer = AutoTokenizer.from_pretrained(name)
        model = AutoModelForImageTextToText.from_pretrained(name, dtype=torch.bfloat16)
        model = model.to(device).eval()
        point = resolve(model).point(args.point)
        result["models"][name] = {}
        for tname, tlist in texts.items():
            x, bos = activations(model, tokenizer, point, tlist, args.max_len)
            entry = result["models"][name][tname] = {}
            for sname, sae in saes.items():
                entry[sname] = {
                    "no_bos": metrics(sae, x[~bos], device),
                    "with_bos": metrics(sae, x, device),
                }
                m, w = entry[sname]["no_bos"], entry[sname]["with_bos"]
                print(
                    f"{name:<24} {tname:<9} {sname:<42} EV {m['ev']:.3f} (con BOS {w['ev']:.3f})  "
                    f"FVU_raw {m['fvu_raw']:.4f} (con BOS {w['fvu_raw']:.4f})  "
                    f"cos {m['cosine']:.3f}  L0 {m['l0']:.0f}",
                    flush=True,
                )
        del model
        torch.cuda.empty_cache()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
