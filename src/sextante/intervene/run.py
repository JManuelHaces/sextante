"""Run several intervention conditions over a dataset and score the generated reports."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from torch import nn

from ..adapters import ModelMap, resolve
from .edits import Edit, Positions, generate
from .metrics import FindingExtractor, KeywordFindings, finding_scores


@dataclass
class Condition:
    """Edits per hook point and where they apply; no edits is the baseline."""

    edits: Mapping[str, Edit | Sequence[Edit]] = field(default_factory=dict)
    positions: Positions = "all"


def run_conditions(
    model: nn.Module | ModelMap,
    batches: Iterable[Mapping[str, Any]],
    conditions: Mapping[str, Condition | Mapping[str, Edit | Sequence[Edit]] | None],
    *,
    tokenizer: Any,
    reference_key: str = "report",
    extractor: FindingExtractor | None = None,
    max_new_tokens: int = 128,
    **generate_kwargs: Any,
) -> dict[str, dict[str, Any]]:
    """Generate a report per sample under each condition and score it against the
    reference in ``meta[reference_key]``.

    ``batches`` are processor outputs for *generation* (prompt only, with the generation
    prompt added), each with a ``meta`` list. They are materialised once and reused for
    every condition. Returns ``{condition: {"texts": [...], **finding_scores}}`` plus a
    ``"references"`` entry.
    """
    model_map = resolve(model)
    batches = list(batches)
    references = [
        str(meta.get(reference_key, "")) for batch in batches for meta in batch.get("meta", [])
    ]
    n_samples = sum(len(b["input_ids"]) for b in batches)
    if len(references) != n_samples:
        raise ValueError(f"Every sample needs meta[{reference_key!r}] with the reference report")
    extractor = extractor or KeywordFindings()
    results: dict[str, dict[str, Any]] = {}
    for name, condition in conditions.items():
        if condition is None:
            condition = Condition()
        elif not isinstance(condition, Condition):
            condition = Condition(dict(condition))
        texts: list[str] = []
        for batch in batches:
            texts += generate(
                model_map,
                batch,
                condition.edits,
                tokenizer=tokenizer,
                positions=condition.positions,
                max_new_tokens=max_new_tokens,
                **generate_kwargs,
            )
        results[name] = {"texts": texts, **finding_scores(texts, references, extractor)}
    results["references"] = {"texts": references}
    return results
