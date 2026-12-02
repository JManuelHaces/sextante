"""Hallucination metrics for generated reports, before and after an intervention.

A *finding extractor* maps a report to the set of findings it asserts as present. The
metrics compare generated reports against references through those sets:

* hallucination rate: asserted findings that the reference does not assert
  (``1 - precision``), and the share of reports with at least one;
* omission rate: reference findings the generated report misses (``1 - recall``).

:class:`KeywordFindings` is a small rule-based extractor (synonym lists plus negation
cues, English and Spanish). Any ``Callable[[str], set[str]]`` works in its place: a
CheXbert / RadGraph labeller, or :func:`llm_findings` with an LLM.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from typing import Any

FindingExtractor = Callable[[str], set[str]]

#: Chest X-ray findings (CheXpert-style), English and Spanish synonyms.
CHEST_XRAY_FINDINGS: dict[str, tuple[str, ...]] = {
    "cardiomegaly": ("cardiomegaly", "enlarged heart", "cardiomegalia", "corazon aumentado"),
    "pleural_effusion": (
        "pleural effusion",
        "effusion",
        "derrame pleural",
        "derrame",
    ),
    "edema": ("pulmonary edema", "edema", "vascular congestion", "congestion vascular"),
    "consolidation": ("consolidation", "consolidacion"),
    "pneumonia": ("pneumonia", "neumonia"),
    "atelectasis": ("atelectasis", "atelectatic", "atelectasia"),
    "pneumothorax": ("pneumothorax", "neumotorax"),
    "nodule_mass": ("nodule", "mass", "nodulo", "masa"),
    "opacity": ("opacity", "opacities", "opacidad", "opacidades", "infiltrate", "infiltrado"),
    "fracture": ("fracture", "fractura"),
    "support_device": (
        "tube",
        "catheter",
        "pacemaker",
        "line",
        "sonda",
        "cateter",
        "marcapasos",
    ),
}

NEGATION_CUES: tuple[str, ...] = (
    # English
    "no",
    "not",
    "without",
    "negative for",
    "free of",
    "no evidence of",
    "no signs of",
    "absence of",
    "resolved",
    "ruled out",
    # Spanish
    "sin",
    "ni",
    "no hay",
    "no se observa",
    "no se observan",
    "no se aprecia",
    "no se aprecian",
    "sin evidencia de",
    "negativo para",
    "ausencia de",
    "descarta",
)


def _normalize(text: str) -> str:
    """Lowercase and strip accents so "Neumotórax" matches "neumotorax"."""
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


class KeywordFindings:
    """Rule-based extractor: a finding is asserted when one of its synonyms appears and
    no negation cue occurs earlier in the same clause, within ``window`` words.

    Clauses end at ``. ; :`` and at contrast words (``but``, ``pero``, ``however``,
    ``sin embargo``), so "no effusion, but cardiomegaly" asserts only cardiomegaly.
    Crude by design; use it to compare conditions on the same model, and a trained
    labeller (CheXbert, RadGraph) for numbers you report.
    """

    _CLAUSE = re.compile(r"[.;:\n]|\bbut\b|\bhowever\b|\bpero\b|\bsin embargo\b|\baunque\b")

    def __init__(
        self,
        vocabulary: Mapping[str, Sequence[str]] = CHEST_XRAY_FINDINGS,
        *,
        negations: Sequence[str] = NEGATION_CUES,
        window: int = 6,
    ) -> None:
        self.window = window
        self.patterns = {
            finding: re.compile(
                r"\b(" + "|".join(re.escape(_normalize(s)) for s in synonyms) + r")\b"
            )
            for finding, synonyms in vocabulary.items()
        }
        self.negation = re.compile(
            r"\b(" + "|".join(re.escape(_normalize(n)) for n in negations) + r")\b"
        )

    def mentions(self, text: str) -> dict[str, bool]:
        """``{finding: asserted}`` for every finding mentioned (negated ones -> False)."""
        out: dict[str, bool] = {}
        for clause in self._CLAUSE.split(_normalize(text)):
            for finding, pattern in self.patterns.items():
                for match in pattern.finditer(clause):
                    before = clause[: match.start()].split()[-self.window :]
                    negated = bool(self.negation.search(" ".join(before)))
                    out[finding] = out.get(finding, False) or not negated
        return out

    def __call__(self, text: str) -> set[str]:
        return {f for f, asserted in self.mentions(text).items() if asserted}


LLM_FINDINGS_TEMPLATE = """\
Read this radiology report and decide, for each finding in the list, whether the report \
states that it is present.

Findings: {findings}

Report:
\"\"\"{report}\"\"\"

A finding that is negated, ruled out or only mentioned as absent is NOT present. Reply \
with a JSON array of the findings from the list that are present, for example \
["{example}"], or [] if none are."""


def llm_findings(llm: Callable[[str], str], findings: Sequence[str]) -> FindingExtractor:
    """An extractor that asks ``llm`` which of ``findings`` a report asserts.

    Use with :func:`sextante.features.claude_llm`. Answers outside ``findings`` are
    dropped.
    """
    allowed = list(findings)

    def extract(report: str) -> set[str]:
        prompt = LLM_FINDINGS_TEMPLATE.format(
            findings=", ".join(allowed), report=report, example=allowed[0]
        )
        match = re.search(r"\[[^\[\]]*\]", llm(prompt))
        if not match:
            return set()
        try:
            values = json.loads(match.group(0))
        except json.JSONDecodeError:
            return set()
        return {v for v in values if v in allowed}

    return extract


def finding_scores(
    generated: Sequence[str],
    references: Sequence[str],
    extractor: FindingExtractor | None = None,
) -> dict[str, Any]:
    """Compare generated reports with references through the findings they assert.

    Micro-averaged over all reports. ``hallucination_rate = 1 - precision`` and
    ``omission_rate = 1 - recall``; both are ``nan`` when undefined (no findings).
    """
    if len(generated) != len(references):
        raise ValueError("Need one reference per generated report")
    extractor = extractor or KeywordFindings()
    tp = fp = fn = 0
    with_hallucination = 0
    per_report = []
    for gen, ref in zip(generated, references, strict=True):
        g, r = extractor(gen), extractor(ref)
        hallucinated, missed = sorted(g - r), sorted(r - g)
        tp += len(g & r)
        fp += len(hallucinated)
        fn += len(missed)
        with_hallucination += bool(hallucinated)
        per_report.append({"asserted": sorted(g), "hallucinated": hallucinated, "omitted": missed})
    nan = float("nan")
    precision = tp / (tp + fp) if tp + fp else nan
    recall = tp / (tp + fn) if tp + fn else nan
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else nan
    return {
        "n_reports": len(generated),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "hallucination_rate": 1 - precision if tp + fp else nan,
        "omission_rate": 1 - recall if tp + fn else nan,
        "reports_with_hallucination": with_hallucination / len(generated) if generated else nan,
        "hallucinated_per_report": fp / len(generated) if generated else nan,
        "per_report": per_report,
    }
