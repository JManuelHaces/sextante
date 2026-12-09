"""Train several SAE architectures on the same activations and compare them.

Architectures (same width, same data, same number of tokens):

* ``topk``        TopK (Gao et al., 2024)
* ``batchtopk``   BatchTopK, the control that isolates the Matryoshka objective
* ``matryoshka``  BatchTopK trained with nested prefixes (Bussmann et al., 2025)
* ``jumprelu``    JumpReLU (Rajamanoharan et al., 2024)

plus, optionally, public Gemma Scope 2 SAEs for the same layer (``--gemma-scope``).

Usage (run on a GPU box)::

    uv run python examples/compare_saes.py out/openi-train llm.17 out/compare-llm17 \
        --eval-store out/openi-eval --d-sae 16384 --k 64 --tokens 30_000_000 \
        --gemma-scope gs2/resid_post/layer_17_width_16k_l0_medium \
        --model google/medgemma-4b-it --data data/openi/openi_eval.jsonl

Writes one folder per trained SAE and ``results.json``; prints a comparison table.
Re-running skips SAEs that are already trained.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

import sextante
from sextante.sae import SAE, ActivationLoader, SAEConfig, TrainConfig, evaluate, train_sae

ARCHS = ("topk", "batchtopk", "matryoshka", "jumprelu")


def sae_config(arch: str, d_in: int, args: argparse.Namespace) -> SAEConfig:
    if arch == "jumprelu":
        return SAEConfig(
            d_in=d_in,
            d_sae=args.d_sae,
            activation="jumprelu",
            jumprelu_init_threshold=args.jumprelu_threshold,
            jumprelu_bandwidth=args.jumprelu_bandwidth,
        )
    prefixes = (
        tuple(args.prefixes) if args.prefixes else (args.d_sae // 16, args.d_sae // 4, args.d_sae)
    )
    return SAEConfig(
        d_in=d_in,
        d_sae=args.d_sae,
        activation="topk" if arch == "topk" else "batchtopk",
        k=args.k,
        matryoshka=prefixes if arch == "matryoshka" else None,
    )


def metrics_for(sae: SAE, store: sextante.ActivationStore, point: str, n_batches: int) -> dict:
    out = {}
    device = sae.W_enc.device
    for rows in ("all", "image", "text"):
        loader = ActivationLoader(
            store, point, 4096, rows=rows, device=device, seed=1, drop_last=False
        )
        try:
            m = evaluate(sae, loader, max_batches=n_batches)
        except ValueError:  # no rows of that kind
            continue
        out[rows] = m
    return out


def _ev(rec: dict, rows: str) -> float:
    return rec.get(rows, {}).get("explained_variance", float("nan"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("store")
    parser.add_argument("point")
    parser.add_argument("out", type=Path)
    parser.add_argument("--eval-store", default=None, help="held-out store (default: store)")
    parser.add_argument("--archs", nargs="+", default=list(ARCHS), choices=ARCHS)
    parser.add_argument("--d-sae", type=int, default=16384)
    parser.add_argument("--k", type=int, default=64)
    parser.add_argument("--prefixes", type=int, nargs="+", default=None)
    parser.add_argument("--l0-coef", type=float, default=0.5)
    parser.add_argument("--jumprelu-threshold", type=float, default=0.1)
    parser.add_argument("--jumprelu-bandwidth", type=float, default=0.05)
    parser.add_argument("--tokens", type=lambda s: int(s.replace("_", "")), default=30_000_000)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument(
        "--dead-after-tokens",
        type=lambda s: int(s.replace("_", "")),
        default=1_000_000,
        help="rows without firing before a latent counts as dead (aux-k revives those); "
        "keep it well below --tokens, or the auxiliary loss never acts",
    )
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rows", choices=["all", "image", "text"], default="all")
    parser.add_argument("--eval-batches", type=int, default=50)
    parser.add_argument("--gemma-scope", nargs="*", default=[], help="Gemma Scope 2 SAE folders")
    parser.add_argument("--model", default=None, help="HF id for the spliced-loss check")
    parser.add_argument("--data", type=Path, default=None, help="JSONL for the spliced loss")
    parser.add_argument("--image-root", type=Path, default=None)
    parser.add_argument("--splice-batches", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    sextante.get_logger()
    store = sextante.ActivationStore(args.store)
    eval_store = sextante.ActivationStore(args.eval_store) if args.eval_store else store
    d_in = store.d(args.point)
    args.out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    saes: dict[str, SAE] = {}
    timings: dict[str, float] = {}
    for arch in args.archs:
        folder = args.out / arch
        if (folder / "cfg.json").exists():
            saes[arch] = SAE.load(folder, device=device)
            continue
        t0 = time.perf_counter()
        result = train_sae(
            store,
            args.point,
            sae_config(arch, d_in, args),
            TrainConfig(
                total_tokens=args.tokens,
                batch_size=args.batch_size,
                lr=args.lr,
                rows=args.rows,
                l0_coef=args.l0_coef,
                dead_after_tokens=args.dead_after_tokens,
                seed=args.seed,
                log_every=500,
            ),
            save_dir=folder,
        )
        timings[arch] = time.perf_counter() - t0
        saes[arch] = result.sae
    for folder in args.gemma_scope:
        sae = SAE.from_gemma_scope(folder, device=device)
        if sae.cfg.metadata.get("point") != args.point or sae.d_in != d_in:
            raise ValueError(f"{folder} reads {sae.cfg.metadata.get('point')}, not {args.point}")
        saes[f"gemma-scope:{Path(folder).name}"] = sae

    results: dict[str, dict] = {
        name: {"reconstruction": metrics_for(sae, eval_store, args.point, args.eval_batches)}
        for name, sae in saes.items()
    }
    for name, seconds in timings.items():
        results[name]["train_seconds"] = seconds

    if args.model and args.data:
        sys.path.insert(0, str(Path(__file__).parent))
        from extract_medgemma import DEFAULT_PROMPT, batches, read_jsonl
        from transformers import AutoModelForImageTextToText, AutoProcessor

        from sextante.sae import spliced_loss

        processor = AutoProcessor.from_pretrained(args.model)
        model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16)
        model = model.to("cuda").eval()
        samples = read_jsonl(args.data)[: 4 * args.splice_batches]
        root = args.image_root or args.data.parent
        # decode the images once; every SAE and splice position reuses the same batches
        data = list(batches(samples, processor, root, 4, DEFAULT_PROMPT))
        for name, sae in saes.items():
            for positions in ("all", "image", "text"):
                key = "spliced" if positions == "all" else f"spliced_{positions}"
                try:
                    results[name][key] = spliced_loss(
                        model,
                        sae,
                        args.point,
                        data,
                        positions=positions,
                        max_batches=args.splice_batches,
                    )
                except ValueError as exc:  # e.g. the model has no image token id
                    print(f"{name}: no {key} ({exc})")

    (args.out / "results.json").write_text(json.dumps(results, indent=2))
    header = f"{'SAE':<44}{'EV':>7}{'EV img':>8}{'EV txt':>8}{'L0':>7}{'dead':>7}{'CE rec':>8}"
    print(header)
    for name, r in results.items():
        rec = r["reconstruction"]
        ce = r.get("spliced", {}).get("loss_recovered", float("nan"))
        print(
            f"{name:<44}{_ev(rec, 'all'):>7.3f}{_ev(rec, 'image'):>8.3f}{_ev(rec, 'text'):>8.3f}"
            f"{rec['all']['l0']:>7.1f}{rec['all']['dead_fraction']:>7.3f}{ce:>8.3f}"
        )
        prefix = {k: v for k, v in rec["all"].items() if k.startswith("explained_variance@")}
        if prefix:
            print("    " + "  ".join(f"{k.split('@')[1]}: {v:.3f}" for k, v in prefix.items()))
    print(f"wrote {args.out / 'results.json'}")


if __name__ == "__main__":
    main()
