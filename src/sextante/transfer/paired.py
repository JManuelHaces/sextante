"""Paired comparisons: the same image under two conditions (EN vs. ES report, two models).

Pairing is done through sample metadata, so it works within one store (EN and ES
versions of each sample) and across stores (the same samples through two models).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor

from ..features.scan import FeatureScan
from .similarity import Matches, activation_similarity


def pair_samples(
    samples: Sequence[Mapping[str, Any]],
    *,
    key: str = "image",
    group: str = "lang",
    values: tuple[Any, Any] = ("en", "es"),
) -> list[tuple[int, int]]:
    """Index pairs ``(i, j)`` of samples sharing ``meta[key]`` with ``meta[group]`` equal
    to ``values[0]`` and ``values[1]``. The first sample of each kind wins."""
    first: dict[Any, int] = {}
    second: dict[Any, int] = {}
    for i, meta in enumerate(samples):
        if key not in meta:
            continue
        target = first if meta.get(group) == values[0] else None
        target = second if meta.get(group) == values[1] else target
        if target is not None:
            target.setdefault(meta[key], i)
    return [(first[k], second[k]) for k in first if k in second]


def align_samples(
    samples_a: Sequence[Mapping[str, Any]],
    samples_b: Sequence[Mapping[str, Any]],
    *,
    key: str = "id",
) -> tuple[list[int], list[int]]:
    """Indices into two stores of the samples they share (matched on ``meta[key]``)."""
    where_b: dict[Any, int] = {}
    for j, meta in enumerate(samples_b):
        if key in meta:
            where_b.setdefault(meta[key], j)
    idx_a, idx_b = [], []
    for i, meta in enumerate(samples_a):
        if meta.get(key) in where_b:
            idx_a.append(i)
            idx_b.append(where_b.pop(meta[key]))
    return idx_a, idx_b


def _pearson_columns(a: Tensor, b: Tensor) -> Tensor:
    a = a.double() - a.double().mean(0)
    b = b.double() - b.double().mean(0)
    denom = a.norm(dim=0) * b.norm(dim=0)
    corr = (a * b).sum(0) / denom
    corr[denom == 0] = float("nan")
    return corr


def paired_feature_table(
    scan: FeatureScan,
    pairs: Sequence[tuple[int, int]],
    *,
    names: tuple[str, str] = ("en", "es"),
    min_frequency: float = 0.01,
    selectivity: float = 0.8,
    shared_corr: float = 0.5,
) -> list[dict[str, Any]]:
    """Per feature of one SAE: does it respond the same to both members of each pair?

    Columns: ``freq:<name>`` (share of pairs where it fires on that side), ``selectivity``
    (``(f_a - f_b) / (f_a + f_b)``, from -1 to 1), ``corr`` (Pearson of per-sample max
    across pairs) and ``label``:

    * ``rare``: fires on fewer than ``min_frequency`` of either side;
    * ``<name>-only``: ``|selectivity| >= selectivity``;
    * ``shared``: ``corr >= shared_corr`` (fires on the same images in both);
    * ``""``: fires in both, but on different samples.
    """
    if not pairs:
        raise ValueError("No pairs")
    idx = torch.tensor(pairs)
    a = scan.sample_max[idx[:, 0]].float()
    b = scan.sample_max[idx[:, 1]].float()
    freq_a = (a > 0).double().mean(0)
    freq_b = (b > 0).double().mean(0)
    total = freq_a + freq_b
    sel = torch.where(total > 0, (freq_a - freq_b) / total, torch.zeros_like(total))
    corr = _pearson_columns(a, b)
    rows = []
    for f in range(scan.d_sae):
        fa, fb, s, c = float(freq_a[f]), float(freq_b[f]), float(sel[f]), float(corr[f])
        if max(fa, fb) < min_frequency:
            label = "rare"
        elif s >= selectivity:
            label = f"{names[0]}-only"
        elif s <= -selectivity:
            label = f"{names[1]}-only"
        elif c >= shared_corr:
            label = "shared"
        else:
            label = ""
        rows.append(
            {
                "feature": f,
                f"freq:{names[0]}": fa,
                f"freq:{names[1]}": fb,
                "selectivity": s,
                "corr": c,
                "label": label,
            }
        )
    return rows


def match_features(
    scan_a: FeatureScan,
    scan_b: FeatureScan,
    idx_a: Sequence[int] | None = None,
    idx_b: Sequence[int] | None = None,
    *,
    top_k: int = 1,
    device: torch.device | str | None = None,
) -> Matches:
    """Match features of two SAEs (any models or widths) by how they co-activate over
    shared samples. ``idx_a`` / ``idx_b`` align the stores (see :func:`align_samples`);
    by default sample ``i`` is the same in both."""
    a = scan_a.sample_max if idx_a is None else scan_a.sample_max[list(idx_a)]
    b = scan_b.sample_max if idx_b is None else scan_b.sample_max[list(idx_b)]
    return activation_similarity(a, b, top_k=top_k, device=device)


def mutual_matches(ab: Matches, ba: Matches, *, min_similarity: float = 0.0) -> list[dict]:
    """Pairs ``(i, j)`` where ``j`` is ``i``'s best match and ``i`` is ``j``'s, sorted by
    similarity. ``ab`` matches A against B and ``ba`` B against A."""
    out = []
    best_ab, best_ba = ab.best.tolist(), ba.best.tolist()
    values = ab.best_value.tolist()
    for i, j in enumerate(best_ab):
        if j >= 0 and best_ba[j] == i and values[i] >= min_similarity:
            out.append({"a": i, "b": j, "similarity": values[i]})
    return sorted(out, key=lambda r: -r["similarity"])
