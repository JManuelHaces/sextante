"""Inter-rater agreement: Cohen's and Fleiss' kappa, Krippendorff's alpha, bootstrap CIs.

All functions take plain Python/NumPy data so they work on any annotation source.
Missing ratings are ``None``. Kappa-type statistics return ``nan`` when they are
undefined (every rating in the same category leaves no expected disagreement).
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from itertools import combinations
from typing import Any, Literal

import numpy as np

Level = Literal["nominal", "ordinal", "interval"]


def _categories(values: Sequence[Any], categories: Sequence[Any] | None) -> list[Any]:
    if categories is not None:
        return list(categories)
    present = {v for v in values if v is not None}
    try:
        return sorted(present)
    except TypeError:  # mixed types: keep first-seen order
        return list(dict.fromkeys(v for v in values if v is not None))


def cohen_kappa(
    a: Sequence[Hashable | None],
    b: Sequence[Hashable | None],
    *,
    weights: Literal["linear", "quadratic"] | None = None,
    categories: Sequence[Hashable] | None = None,
) -> float:
    """Cohen's kappa between two raters over the items both rated.

    ``weights`` gives the weighted kappa for ordinal ratings; categories are ordered as
    in ``categories`` (default: sorted values).
    """
    if len(a) != len(b):
        raise ValueError("Both raters need one entry per item (None for missing)")
    pairs = [(x, y) for x, y in zip(a, b, strict=True) if x is not None and y is not None]
    if not pairs:
        return float("nan")
    cats = _categories([v for p in pairs for v in p], categories)
    index = {c: i for i, c in enumerate(cats)}
    k = len(cats)
    observed = np.zeros((k, k))
    for x, y in pairs:
        observed[index[x], index[y]] += 1
    observed /= observed.sum()
    expected = np.outer(observed.sum(1), observed.sum(0))
    i, j = np.indices((k, k))
    if weights is None:
        w = (i != j).astype(float)
    elif weights == "linear":
        w = np.abs(i - j) / max(k - 1, 1)
    elif weights == "quadratic":
        w = ((i - j) / max(k - 1, 1)) ** 2
    else:
        raise ValueError(f"Unknown weights {weights!r}")
    expected_dis = float((w * expected).sum())
    if expected_dis == 0:
        return float("nan")
    return 1.0 - float((w * observed).sum()) / expected_dis


def fleiss_kappa(counts: np.ndarray | Sequence[Sequence[float]]) -> float:
    """Fleiss' kappa from an ``[items, categories]`` table of rating counts.

    Items may have different numbers of raters; items with fewer than two are skipped.
    """
    table = np.asarray(counts, dtype=float)
    n_i = table.sum(1)
    table, n_i = table[n_i >= 2], n_i[n_i >= 2]
    if len(table) == 0:
        return float("nan")
    p_i = ((table**2).sum(1) - n_i) / (n_i * (n_i - 1))
    p_j = table.sum(0) / n_i.sum()
    p_e = float((p_j**2).sum())
    if p_e == 1:
        return float("nan")
    return (float(p_i.mean()) - p_e) / (1 - p_e)


def counts_table(
    ratings: Sequence[Sequence[Hashable | None]], categories: Sequence[Hashable] | None = None
) -> tuple[np.ndarray, list[Hashable]]:
    """``[items, raters]`` ratings (``None`` = missing) to an ``[items, categories]`` table."""
    cats = _categories([v for row in ratings for v in row], categories)
    index = {c: i for i, c in enumerate(cats)}
    table = np.zeros((len(ratings), len(cats)))
    for u, row in enumerate(ratings):
        for v in row:
            if v is not None:
                table[u, index[v]] += 1
    return table, cats


def percent_agreement(ratings: Sequence[Sequence[Hashable | None]]) -> float:
    """Mean share of agreeing rater pairs per item (items with at least two ratings)."""
    shares = []
    for row in ratings:
        values = [v for v in row if v is not None]
        pairs = list(combinations(values, 2))
        if pairs:
            shares.append(sum(x == y for x, y in pairs) / len(pairs))
    return float(np.mean(shares)) if shares else float("nan")


def krippendorff_alpha(
    ratings: Sequence[Sequence[Any]],
    *,
    level: Level = "nominal",
    categories: Sequence[Any] | None = None,
) -> float:
    """Krippendorff's alpha for ``[items, raters]`` ratings with ``None`` for missing.

    ``level`` picks the difference function: ``nominal`` (categories), ``ordinal``
    (ranks, ordered as ``categories`` or sorted) or ``interval`` (numeric values).
    Follows Krippendorff (2011), "Computing Krippendorff's Alpha-Reliability".
    """
    flat = [v for row in ratings for v in row if v is not None]
    cats = _categories(flat, categories)
    index = {c: i for i, c in enumerate(cats)}
    k = len(cats)
    coincidence = np.zeros((k, k))
    for row in ratings:
        values = [index[v] for v in row if v is not None]
        m = len(values)
        if m < 2:
            continue
        for x in range(m):
            for y in range(m):
                if x != y:
                    coincidence[values[x], values[y]] += 1.0 / (m - 1)
    n_c = coincidence.sum(1)
    n = n_c.sum()
    if n <= 1:
        return float("nan")
    i, j = np.indices((k, k))
    if level == "nominal":
        delta = (i != j).astype(float)
    elif level == "ordinal":
        cum = np.concatenate([[0.0], np.cumsum(n_c)])
        lo, hi = np.minimum(i, j), np.maximum(i, j)
        delta = (cum[hi + 1] - cum[lo] - (n_c[i] + n_c[j]) / 2) ** 2
    elif level == "interval":
        values = np.asarray(cats, dtype=float)
        delta = (values[i] - values[j]) ** 2
    else:
        raise ValueError(f"Unknown level {level!r}")
    observed = float((coincidence * delta).sum()) / n
    expected = float((np.outer(n_c, n_c) * delta).sum()) / (n * (n - 1))
    if expected == 0:
        return float("nan")
    return 1.0 - observed / expected


def bootstrap_ci(
    statistic: Callable[[list[Any]], float],
    units: Sequence[Any],
    *,
    n_boot: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap interval of ``statistic`` resampling ``units`` (items).

    Resamples where the statistic is undefined (``nan``) are dropped.
    """
    rng = np.random.default_rng(seed)
    units = list(units)
    values = []
    for _ in range(n_boot):
        sample = [units[i] for i in rng.integers(0, len(units), len(units))]
        value = statistic(sample)
        if not np.isnan(value):
            values.append(value)
    if not values:
        return float("nan"), float("nan")
    tail = (1 - confidence) / 2 * 100
    lo, hi = np.percentile(values, [tail, 100 - tail])
    return float(lo), float(hi)
