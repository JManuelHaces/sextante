"""Annotation questions and records: what clinicians answer and how answers are loaded.

Answers come back either as the JSON file the HTML package downloads or as a CSV with
columns ``annotator, item, question, value`` (the template written next to the package,
for annotators who prefer a spreadsheet). Both load into :class:`Annotations`.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

QuestionKind = Literal["choice", "scale", "text"]

DETECTED = "detected"  # question id of the blinded detection task


@dataclass(frozen=True)
class Question:
    """One question asked per feature.

    ``choice`` questions store the option key; ``scale`` questions store an integer in
    ``[low, high]``; ``text`` questions store free text. ``options`` maps stored values to
    the labels shown to annotators (for ``scale``, labels of the ends are enough).
    """

    id: str
    prompt: str
    kind: QuestionKind = "choice"
    options: tuple[tuple[Any, str], ...] = ()
    low: int = 1
    high: int = 5
    required: bool = True

    @property
    def values(self) -> list[Any]:
        """Possible stored values, in order (for agreement statistics)."""
        if self.kind == "scale":
            return list(range(self.low, self.high + 1))
        return [value for value, _ in self.options]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "prompt": self.prompt,
            "kind": self.kind,
            "options": [list(o) for o in self.options],
            "low": self.low,
            "high": self.high,
            "required": self.required,
        }


_CATEGORY = {
    "en": (
        ("finding", "Clinical finding / pathology"),
        ("anatomy", "Normal anatomy / location"),
        ("image", "Image property (acquisition, device, view, quality)"),
        ("wording", "Report wording or structure"),
        ("artifact", "Dataset artifact (marker, text, institution-specific)"),
        ("none", "Not interpretable"),
    ),
    "es": (
        ("finding", "Hallazgo clínico / patología"),
        ("anatomy", "Anatomía normal / localización"),
        ("image", "Propiedad de la imagen (adquisición, equipo, proyección, calidad)"),
        ("wording", "Redacción o estructura del reporte"),
        ("artifact", "Artefacto del conjunto de datos (marcador, texto, propio del hospital)"),
        ("none", "No interpretable"),
    ),
}

_TEXT = {
    "en": {
        "concept": "In a few words, what do the highlighted regions and words have in common?",
        "category": "What kind of concept is it?",
        "relevance": "How clinically meaningful is it? (1 = not at all, 5 = very)",
        "confidence": "How confident are you in your answers for this feature? (1-5)",
        "match": "Does the automatic explanation describe the same concept?",
        "match_options": (("yes", "Yes"), ("partial", "Partially"), ("no", "No")),
    },
    "es": {
        "concept": "En pocas palabras, ¿qué tienen en común las regiones y palabras resaltadas?",
        "category": "¿Qué tipo de concepto es?",
        "relevance": "¿Qué tan relevante es clínicamente? (1 = nada, 5 = mucho)",
        "confidence": "¿Qué tan seguro está de sus respuestas para esta feature? (1-5)",
        "match": "¿La explicación automática describe el mismo concepto?",
        "match_options": (("yes", "Sí"), ("partial", "Parcialmente"), ("no", "No")),
    },
}


def default_questions(language: str = "en", *, explanation: bool = False) -> list[Question]:
    """The standard questionnaire (``language`` is ``"en"`` or ``"es"``).

    With ``explanation``, adds whether the automatic (LLM) explanation matches; the
    package shows that explanation only after the annotator wrote their own description.
    """
    if language not in _TEXT:
        raise ValueError(f"language must be one of {sorted(_TEXT)}")
    t = _TEXT[language]
    questions = [
        Question("concept", t["concept"], "text"),
        Question("category", t["category"], "choice", _CATEGORY[language]),
        Question("relevance", t["relevance"], "scale"),
        Question("confidence", t["confidence"], "scale"),
    ]
    if explanation:
        questions.append(Question("explanation_match", t["match"], "choice", t["match_options"]))
    return questions


@dataclass(frozen=True)
class Annotation:
    """One answer: ``annotator`` gave ``value`` to ``question`` about ``item``."""

    annotator: str
    item: str
    question: str
    value: Any


def _scalar(value: Any) -> Any:
    """CSV cells are strings: turn integers back into ints."""
    if isinstance(value, str):
        text = value.strip()
        if text.lstrip("-").isdigit():
            return int(text)
        return text
    return value


@dataclass
class Annotations:
    """A flat list of :class:`Annotation` with helpers to reshape it for statistics."""

    records: list[Annotation] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self):
        return iter(self.records)

    def __add__(self, other: Annotations) -> Annotations:
        return Annotations(self.records + other.records)

    @property
    def annotators(self) -> list[str]:
        return sorted({r.annotator for r in self.records})

    @property
    def items(self) -> list[str]:
        return sorted({r.item for r in self.records})

    @property
    def questions(self) -> list[str]:
        return list(dict.fromkeys(r.question for r in self.records))

    def filter(
        self,
        *,
        question: str | None = None,
        annotators: Iterable[str] | None = None,
        items: Iterable[str] | None = None,
    ) -> Annotations:
        keep_a = set(annotators) if annotators is not None else None
        keep_i = set(items) if items is not None else None
        return Annotations(
            [
                r
                for r in self.records
                if (question is None or r.question == question)
                and (keep_a is None or r.annotator in keep_a)
                and (keep_i is None or r.item in keep_i)
            ]
        )

    def get(self, annotator: str, item: str, question: str) -> Any:
        for r in reversed(self.records):  # the last answer wins
            if (r.annotator, r.item, r.question) == (annotator, item, question):
                return r.value
        return None

    def matrix(
        self, question: str, *, annotators: Sequence[str] | None = None
    ) -> tuple[list[str], list[str], list[list[Hashable | None]]]:
        """``(items, annotators, ratings)`` with ``ratings[item][annotator]`` or ``None``."""
        sub = self.filter(question=question)
        raters = list(annotators) if annotators is not None else sub.annotators
        cells = {(r.item, r.annotator): r.value for r in sub.records}
        items = sub.items
        ratings = [[cells.get((i, a)) for a in raters] for i in items]
        return items, raters, ratings

    def with_rater(self, name: str, values: Mapping[str, Any], question: str) -> Annotations:
        """Add a reference rater (e.g. autointerp labels) for ``question``."""
        extra = [Annotation(name, str(k), question, v) for k, v in values.items()]
        return Annotations(self.records + extra)

    def to_rows(self) -> list[dict[str, Any]]:
        rows = []
        for r in self.records:
            value = r.value
            if isinstance(value, (list, tuple)):
                value = " ".join(map(str, value))
            rows.append(
                {"annotator": r.annotator, "item": r.item, "question": r.question, "value": value}
            )
        return rows

    def save_csv(self, path: str | Path) -> Path:
        path = Path(path)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=["annotator", "item", "question", "value"])
            writer.writeheader()
            writer.writerows(self.to_rows())
        return path


def _from_json(data: Mapping[str, Any]) -> list[Annotation]:
    annotator = str(data.get("annotator") or "").strip()
    if not annotator:
        raise ValueError("Annotation file has no annotator name")
    records = []
    for item, answers in data.get("answers", {}).items():
        for question, value in answers.items():
            if value is None or value == "":
                continue
            records.append(Annotation(annotator, item, question, value))
    for item, picked in data.get("detected", {}).items():
        records.append(Annotation(annotator, item, DETECTED, sorted(picked)))
    return records


def _from_csv(path: Path) -> list[Annotation]:
    records = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            annotator = (row.get("annotator") or "").strip()
            value = (row.get("value") or "").strip()
            if not annotator or value == "":
                continue
            question = row["question"].strip()
            if question == DETECTED:
                parsed: Any = sorted(value.replace(",", " ").replace(";", " ").split())
            else:
                parsed = _scalar(value)
            records.append(Annotation(annotator, row["item"].strip(), question, parsed))
    return records


def load_annotations(*paths: str | Path) -> Annotations:
    """Load answer files (``.json`` from the HTML package, or ``.csv``); directories are
    searched for both. Blank answers are skipped."""
    files: list[tuple[Path, bool]] = []
    for p in map(Path, paths):
        if p.is_dir():
            files += [(f, True) for f in sorted(p.iterdir()) if f.suffix in {".json", ".csv"}]
        else:
            files.append((p, False))
    records: list[Annotation] = []
    for f, found in files:
        if f.suffix == ".csv":
            records += _from_csv(f)
            continue
        data = json.loads(f.read_text(encoding="utf-8"))
        if found and not ("answers" in data or "detected" in data):
            continue  # e.g. the package's key.json
        records += _from_json(data)
    return Annotations(records)
