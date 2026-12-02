"""Turn returned annotations into results: agreement, consensus, human detection scores."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from itertools import combinations
from typing import Any

import numpy as np

from .agreement import (
    Level,
    bootstrap_ci,
    cohen_kappa,
    counts_table,
    fleiss_kappa,
    krippendorff_alpha,
    percent_agreement,
)
from .annotations import DETECTED, Annotations, Question
from .package import ValidationPackage


def _question(question: str | Question, package: ValidationPackage | None) -> Question | None:
    if isinstance(question, Question):
        return question
    if package is not None:
        for q in package.questions:
            if q.id == question:
                return q
    return None


def agreement(
    annotations: Annotations,
    question: str | Question,
    *,
    package: ValidationPackage | None = None,
    level: Level | None = None,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Agreement among annotators on one question, over the items they rated.

    ``level`` defaults to ``ordinal`` for scale questions and ``nominal`` otherwise (the
    question definition comes from ``package`` when ``question`` is an id). Pairwise
    Cohen's kappa is quadratically weighted for ordinal questions. ``alpha_ci`` is a
    percentile bootstrap over items (``n_boot=0`` skips it).
    """
    q = _question(question, package)
    qid = q.id if q is not None else str(question)
    if q is not None and q.kind == "text":
        raise ValueError(f"{qid!r} is free text; agreement needs categories or a scale")
    if level is None:
        level = "ordinal" if q is not None and q.kind == "scale" else "nominal"
    categories = q.values if q is not None and q.values else None
    items, raters, ratings = annotations.matrix(qid)
    if len(raters) < 2:
        raise ValueError(f"Need at least two annotators for {qid!r}, found {raters}")

    def alpha(rows: list[list[Any]]) -> float:
        return krippendorff_alpha(rows, level=level, categories=categories)

    pairwise = {}
    weights = "quadratic" if level != "nominal" else None
    for i, j in combinations(range(len(raters)), 2):
        a = [row[i] for row in ratings]
        b = [row[j] for row in ratings]
        pairwise[(raters[i], raters[j])] = cohen_kappa(a, b, weights=weights, categories=categories)
    finite = [k for k in pairwise.values() if not np.isnan(k)]
    result = {
        "question": qid,
        "level": level,
        "n_items": sum(sum(v is not None for v in row) >= 2 for row in ratings),
        "n_annotators": len(raters),
        "percent_agreement": percent_agreement(ratings),
        "fleiss_kappa": fleiss_kappa(counts_table(ratings, categories)[0]),
        "krippendorff_alpha": alpha(ratings),
        "pairwise_kappa": pairwise,
        "mean_pairwise_kappa": float(np.mean(finite)) if finite else float("nan"),
    }
    if n_boot:
        result["alpha_ci"] = bootstrap_ci(alpha, ratings, n_boot=n_boot, seed=seed)
    return result


def consensus(annotations: Annotations, question: str) -> dict[str, Any]:
    """Majority answer per item (``None`` on ties); scale answers use the median."""
    out = {}
    items, _, ratings = annotations.matrix(question)
    for item, row in zip(items, ratings, strict=True):
        values = [v for v in row if v is not None]
        if not values:
            out[item] = None
        elif all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
            out[item] = float(np.median(values))
        else:
            ranked = Counter(values).most_common()
            tie = len(ranked) > 1 and ranked[0][1] == ranked[1][1]
            out[item] = None if tie else ranked[0][0]
    return out


def compare_to_reference(
    annotations: Annotations,
    reference: Mapping[Any, Any],
    question: str,
    *,
    package: ValidationPackage | None = None,
    weights: str | None = None,
) -> dict[str, float]:
    """Cohen's kappa of each annotator, and of the consensus, against reference labels.

    ``reference`` maps items to labels, e.g. automatic labels for each feature; integer
    keys are read as feature indices and translated to codes through ``package``.
    """
    if package is not None:
        reference = {
            (package.code_of(k) if isinstance(k, int) else k): v for k, v in reference.items()
        }
    q = _question(question, package)
    categories = q.values if q is not None and q.values else None
    items, raters, ratings = annotations.matrix(question)
    ref = [reference.get(i) for i in items]
    out = {
        rater: cohen_kappa([row[j] for row in ratings], ref, weights=weights, categories=categories)
        for j, rater in enumerate(raters)
    }
    agreed = consensus(annotations, question)
    out["consensus"] = cohen_kappa(
        [agreed.get(i) for i in items], ref, weights=weights, categories=categories
    )
    return out


def detection_scores(annotations: Annotations, package: ValidationPackage) -> list[dict[str, Any]]:
    """Balanced accuracy of each annotator on each feature's detection task.

    The human counterpart of :func:`sextante.features.detection_score`: 0.5 means the
    annotator's reading of the feature does not tell activating samples apart.
    """
    rows = []
    for r in annotations.filter(question=DETECTED):
        truth = package.detection_truth(r.item)
        positives = {i for i, active in truth.items() if active}
        negatives = set(truth) - positives
        if not positives or not negatives:
            continue
        picked = set(r.value)
        tpr = len(picked & positives) / len(positives)
        tnr = len(negatives - picked) / len(negatives)
        rows.append(
            {
                "annotator": r.annotator,
                "item": r.item,
                "feature": package.features.get(r.item),
                "true_positive_rate": tpr,
                "true_negative_rate": tnr,
                "balanced_accuracy": (tpr + tnr) / 2,
            }
        )
    return rows


def feature_summary(
    annotations: Annotations,
    package: ValidationPackage,
    *,
    autointerp: Mapping[int, Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """One row per feature: consensus answers, how many agree, human detection score.

    For each choice question: ``<id>`` (majority answer) and ``<id>_share`` (fraction of
    annotators who gave it). Scale questions: ``<id>`` (median) and ``<id>_mean``. Text
    questions are joined with `` | ``. ``autointerp`` (``{feature: interpret_feature()
    result}``) adds the LLM's explanation and detection score next to the human one.
    """
    detection: dict[str, list[float]] = {}
    for row in detection_scores(annotations, package):
        detection.setdefault(row["item"], []).append(row["balanced_accuracy"])
    rows = []
    for code, feature in package.features.items():
        sub = annotations.filter(items=[code])
        row: dict[str, Any] = {
            "code": code,
            "feature": feature,
            "n_annotators": len(sub.annotators),
        }
        for q in package.questions:
            values = [r.value for r in sub.filter(question=q.id)]
            if q.kind == "text":
                row[q.id] = " | ".join(str(v) for v in values if str(v).strip())
            elif q.kind == "scale":
                nums = [float(v) for v in values]
                row[q.id] = float(np.median(nums)) if nums else None
                row[f"{q.id}_mean"] = float(np.mean(nums)) if nums else None
            else:
                ranked = Counter(values).most_common()
                tie = len(ranked) > 1 and ranked[0][1] == ranked[1][1]
                row[q.id] = ranked[0][0] if ranked and not tie else None
                row[f"{q.id}_share"] = ranked[0][1] / len(values) if ranked else None
        scores = detection.get(code, [])
        row["human_detection"] = float(np.mean(scores)) if scores else None
        if package.explanations.get(code):
            row["explanation"] = package.explanations[code]
        if autointerp is not None and feature in autointerp:
            result = autointerp[feature]
            row["explanation"] = result.get("explanation") or row.get("explanation")
            row["llm_detection"] = result.get("detection", {}).get("balanced_accuracy")
        rows.append(row)
    return rows


def summarize(
    annotations: Annotations,
    package: ValidationPackage,
    *,
    questions: Sequence[str] | None = None,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Agreement for every categorical/scale question plus mean human detection score."""
    ids = questions or [q.id for q in package.questions if q.kind != "text"]
    out: dict[str, Any] = {"annotators": annotations.annotators, "agreement": {}}
    for qid in ids:
        try:
            out["agreement"][qid] = agreement(
                annotations, qid, package=package, n_boot=n_boot, seed=seed
            )
        except ValueError as exc:
            out["agreement"][qid] = {"error": str(exc)}
    scores = [r["balanced_accuracy"] for r in detection_scores(annotations, package)]
    out["human_detection"] = float(np.mean(scores)) if scores else None
    return out
