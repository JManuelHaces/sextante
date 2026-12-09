"""Pick JumpReLU settings (initial threshold and sparsity coefficient) per target L0.

With a training budget of millions (not billions) of tokens, a JumpReLU SAE's L0 is set
mostly by its initial threshold (``log_threshold`` moves by about the learning rate per
step) and only weakly by ``l0_coef``. So, for each target L0:

1. a first threshold is the quantile of the freshly initialised SAE's pre-activations
   (inputs scaled and centred as in training) that fires ``target`` latents per row;
2. short runs at that threshold and at half of it measure the trained L0;
   log L0 is interpolated against log threshold to land on the target.

``l0_coef`` is fixed (``--coef``). Prints ``threshold:coef`` per target and writes
``calibration.json``::

    python examples/calibrate_jumprelu.py runs/openi/acts-train llm.17 runs/openi/calib \
        --targets 32 64 128
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

import sextante
from sextante.sae import SAE, ActivationLoader, SAEConfig, TrainConfig, evaluate, train_sae
from sextante.sae.data import estimate_norm_scale


def config(d_in: int, d_sae: int, threshold: float) -> SAEConfig:
    return SAEConfig(
        d_in=d_in,
        d_sae=d_sae,
        activation="jumprelu",
        jumprelu_init_threshold=threshold,
        jumprelu_bandwidth=0.05,
    )


@torch.no_grad()
def initial_thresholds(store, point: str, d_sae: int, targets: list[float]) -> list[float]:
    torch.manual_seed(0)
    d_in = store.d(point)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sae = SAE(config(d_in, d_sae, 1.0)).to(device)
    scale = estimate_norm_scale(store, point)
    x = next(iter(ActivationLoader(store, point, 8192, device=device, seed=2))).float() * scale
    pre = (x - x.mean(0)) @ sae.W_enc + sae.b_enc  # same scaling and b_dec init as training
    flat = pre.flatten()
    flat = flat[torch.randperm(len(flat), device=device)[:4_000_000]]
    return [float(flat.quantile(1 - t / d_sae)) for t in targets]


def interpolate(points: list[tuple[float, float]], target: float) -> float:
    """Threshold whose L0 is ``target``: log-log line through the two measured points,
    clamped to a factor of 4 beyond them."""
    (t0, l0), (t1, l1) = points
    x0, y0, x1, y1 = math.log(t0), math.log(max(l0, 1e-3)), math.log(t1), math.log(max(l1, 1e-3))
    if y0 == y1:
        return t0
    x = x0 + (math.log(target) - y0) * (x1 - x0) / (y1 - y0)
    lo, hi = min(x0, x1) - math.log(4), max(x0, x1) + math.log(4)
    return math.exp(min(max(x, lo), hi))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("store")
    parser.add_argument("point")
    parser.add_argument("out", type=Path)
    parser.add_argument("--targets", type=float, nargs="+", default=[32, 64, 128])
    parser.add_argument("--coef", type=float, default=1.0)
    parser.add_argument("--d-sae", type=int, default=16384)
    parser.add_argument("--tokens", type=lambda s: int(s.replace("_", "")), default=3_000_000)
    args = parser.parse_args()

    sextante.get_logger()
    store = sextante.ActivationStore(args.store)
    d_in = store.d(args.point)
    thresholds = initial_thresholds(store, args.point, args.d_sae, args.targets)
    record = {"targets": args.targets, "tokens": args.tokens, "runs": []}
    pairs = []
    for target, first in zip(args.targets, thresholds, strict=True):
        points = []
        for threshold in (first, first / 2):
            res = train_sae(
                store,
                args.point,
                config(d_in, args.d_sae, threshold),
                TrainConfig(
                    total_tokens=args.tokens,
                    l0_coef=args.coef,
                    warmup_steps=100,
                    sparsity_warmup_steps=100,
                    log_every=10_000,
                ),
            )
            loader = ActivationLoader(store, args.point, 4096, device=res.sae.W_enc.device, seed=1)
            l0 = evaluate(res.sae, loader, max_batches=20)["l0"]
            print(f"target {target:g}: threshold {threshold:.3f} -> L0 {l0:.1f}", flush=True)
            points.append((threshold, l0))
            record["runs"].append({"target": target, "threshold": threshold, "l0": l0})
        pairs.append((interpolate(points, target), args.coef))
    record["chosen"] = [{"threshold": t, "coef": c} for t, c in pairs]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "calibration.json").write_text(json.dumps(record, indent=2))
    print(" ".join(f"{t:.4g}:{c:.4g}" for t, c in pairs))


if __name__ == "__main__":
    main()
