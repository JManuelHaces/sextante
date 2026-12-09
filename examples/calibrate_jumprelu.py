"""Pick JumpReLU sparsity coefficients that land near target L0 values.

JumpReLU sets its L0 through ``l0_coef``, which depends on the data. Short runs at a few
coefficients give L0(coef); interpolating log L0 against log coef gives one coefficient
per target. Prints the coefficients (space separated) and writes ``calibration.json``::

    python examples/calibrate_jumprelu.py runs/openi/acts-train llm.17 runs/openi/calib \
        --targets 32 64 128
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import sextante
from sextante.sae import ActivationLoader, SAEConfig, TrainConfig, evaluate, train_sae


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("store")
    parser.add_argument("point")
    parser.add_argument("out", type=Path)
    parser.add_argument("--targets", type=float, nargs="+", default=[32, 64, 128])
    parser.add_argument("--coefs", type=float, nargs="+", default=[0.1, 0.3, 1.0, 3.0, 10.0])
    parser.add_argument("--d-sae", type=int, default=16384)
    parser.add_argument("--tokens", type=lambda s: int(s.replace("_", "")), default=3_000_000)
    args = parser.parse_args()

    sextante.get_logger()
    store = sextante.ActivationStore(args.store)
    d_in = store.d(args.point)
    points = []
    for coef in args.coefs:
        res = train_sae(
            store,
            args.point,
            SAEConfig(
                d_in=d_in,
                d_sae=args.d_sae,
                activation="jumprelu",
                jumprelu_init_threshold=0.1,
                jumprelu_bandwidth=0.05,
            ),
            TrainConfig(
                total_tokens=args.tokens,
                l0_coef=coef,
                warmup_steps=100,
                sparsity_warmup_steps=200,
                log_every=10_000,
            ),
        )
        loader = ActivationLoader(store, args.point, 4096, device=res.sae.W_enc.device, seed=1)
        l0 = evaluate(res.sae, loader, max_batches=20)["l0"]
        print(f"l0_coef {coef:g}: L0 {l0:.1f}", flush=True)
        points.append((coef, l0))
    usable = sorted((math.log(c), math.log(l0)) for c, l0 in points if l0 > 0)
    chosen = []
    for t in args.targets:
        lt = math.log(t)
        # L0 falls as the coefficient grows: find the bracketing pair, else extrapolate
        pairs = list(zip(usable, usable[1:], strict=False))
        pick = next(
            ((a, b) for a, b in pairs if min(a[1], b[1]) <= lt <= max(a[1], b[1])),
            pairs[0] if lt > usable[0][1] else pairs[-1],
        )
        (x0, y0), (x1, y1) = pick
        x = x0 if y1 == y0 else x0 + (lt - y0) * (x1 - x0) / (y1 - y0)
        chosen.append(math.exp(x))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "calibration.json").write_text(
        json.dumps(
            {"points": points, "targets": args.targets, "coefs": chosen, "tokens": args.tokens},
            indent=2,
        )
    )
    print(" ".join(f"{c:.4g}" for c in chosen))


if __name__ == "__main__":
    main()
