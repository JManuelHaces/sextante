"""Pick JumpReLU settings (initial threshold and sparsity coefficient) per target L0.

With a training budget of millions (not billions) of tokens, a JumpReLU SAE's L0 stays
close to where its initial threshold puts it: ``log_threshold`` moves by about the
learning rate per step. So, for each target L0:

1. the initial threshold is the quantile of the freshly initialised SAE's
   pre-activations (inputs scaled and centred as in training) that fires ``target``
   latents per row on average;
2. short runs at a few ``l0_coef`` values, starting from that threshold, measure L0;
   log L0 is interpolated against log ``l0_coef`` to pick the coefficient.

Prints one ``threshold:coef`` pair per target and writes ``calibration.json``::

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
    """Coefficient whose L0 is ``target`` (log-log, clamped to the measured range)."""
    pts = sorted((math.log(c), math.log(max(l0, 1e-3))) for c, l0 in points)
    lt = math.log(target)
    for (x0, y0), (x1, y1) in zip(pts, pts[1:], strict=False):
        if min(y0, y1) <= lt <= max(y0, y1) and y0 != y1:
            return math.exp(x0 + (lt - y0) * (x1 - x0) / (y1 - y0))
    best = min(pts, key=lambda p: abs(p[1] - lt))  # target outside the range: closest
    return math.exp(best[0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("store")
    parser.add_argument("point")
    parser.add_argument("out", type=Path)
    parser.add_argument("--targets", type=float, nargs="+", default=[32, 64, 128])
    parser.add_argument("--coefs", type=float, nargs="+", default=[0.1, 1.0, 10.0])
    parser.add_argument("--d-sae", type=int, default=16384)
    parser.add_argument("--tokens", type=lambda s: int(s.replace("_", "")), default=3_000_000)
    args = parser.parse_args()

    sextante.get_logger()
    store = sextante.ActivationStore(args.store)
    d_in = store.d(args.point)
    thresholds = initial_thresholds(store, args.point, args.d_sae, args.targets)
    record = {"targets": args.targets, "tokens": args.tokens, "runs": []}
    pairs = []
    for target, threshold in zip(args.targets, thresholds, strict=True):
        points = []
        for coef in args.coefs:
            res = train_sae(
                store,
                args.point,
                config(d_in, args.d_sae, threshold),
                TrainConfig(
                    total_tokens=args.tokens,
                    l0_coef=coef,
                    warmup_steps=100,
                    sparsity_warmup_steps=100,
                    log_every=10_000,
                ),
            )
            loader = ActivationLoader(store, args.point, 4096, device=res.sae.W_enc.device, seed=1)
            l0 = evaluate(res.sae, loader, max_batches=20)["l0"]
            print(
                f"target {target:g}: threshold {threshold:.3f}, l0_coef {coef:g} -> L0 {l0:.1f}",
                flush=True,
            )
            points.append((coef, l0))
            record["runs"].append(
                {"target": target, "threshold": threshold, "coef": coef, "l0": l0}
            )
        pairs.append((threshold, interpolate(points, target)))
    record["chosen"] = [{"threshold": t, "coef": c} for t, c in pairs]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "calibration.json").write_text(json.dumps(record, indent=2))
    print(" ".join(f"{t:.4g}:{c:.4g}" for t, c in pairs))


if __name__ == "__main__":
    main()
