"""Annotation packages: a self-contained HTML page per batch of features for clinicians.

A package is a directory with:

``index.html``
    Opens in any browser, no server or internet needed. Annotators read the top
    examples of each feature (image heatmap + highlighted report tokens), answer the
    questionnaire, do a blinded detection task, and download their answers as JSON.
    Progress is kept in the browser between sessions.
``answers_template.csv``
    The same questions as a spreadsheet, for annotators who prefer one.
``key.json``
    Maps the anonymous feature codes (``F01`` ...) back to SAE features and holds the
    detection answer key. **Do not send it to annotators.**

Features are shown under shuffled anonymous codes so neither the feature index nor any
automatic label hints at the answer. The detection task mixes held-out activating
samples with non-activating ones, shown without heatmaps, and asks which ones show the
concept; it measures whether the annotator's reading of the feature generalises (the
human counterpart of :func:`sextante.features.detection_score`).
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import json
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

from ..activations import ActivationStore
from ..features.examples import Tokenizer, patch_grid, sample_activations, token_activations
from ..features.render import heatmap_overlay, image_data_uri, tokens_html
from ..features.scan import FeatureScan
from ..sae import SAE
from ._page import UI, render_page
from .annotations import Question, default_questions

ImageLoader = Callable[[Mapping[str, Any]], Image.Image | None]


def path_loader(root: str | Path, key: str = "image") -> ImageLoader:
    """Load ``root / meta[key]`` (``None`` when the sample has no such entry)."""
    root = Path(root)

    def load(meta: Mapping[str, Any]) -> Image.Image | None:
        rel = meta.get(key)
        return Image.open(root / rel) if rel else None

    return load


@dataclass
class ValidationPackage:
    """The answer key of an exported package (read back from ``key.json``)."""

    path: Path
    key: dict[str, Any]

    @classmethod
    def load(cls, path: str | Path) -> ValidationPackage:
        path = Path(path)
        file = path / "key.json" if path.is_dir() else path
        return cls(file.parent, json.loads(file.read_text(encoding="utf-8")))

    @property
    def package_id(self) -> str:
        return self.key["package_id"]

    @property
    def codes(self) -> list[str]:
        return list(self.key["features"])

    @property
    def features(self) -> dict[str, int]:
        """``{code: feature index}``."""
        return {c: int(f) for c, f in self.key["features"].items()}

    def code_of(self, feature: int) -> str:
        for code, f in self.features.items():
            if f == feature:
                return code
        raise KeyError(f"Feature {feature} is not in this package")

    @property
    def questions(self) -> list[Question]:
        return [
            Question(
                q["id"],
                q["prompt"],
                q["kind"],
                tuple(tuple(o) for o in q["options"]),
                q["low"],
                q["high"],
                q["required"],
            )
            for q in self.key["questions"]
        ]

    def detection_truth(self, code: str) -> dict[str, bool]:
        """``{detection item id: is the feature active on it}`` for one feature."""
        return {i: d["active"] for i, d in self.key["detection"].get(code, {}).items()}

    @property
    def explanations(self) -> dict[str, str]:
        return dict(self.key.get("explanations", {}))


def _detection_samples(
    scan: FeatureScan,
    feature: int,
    ranked: list[int],
    n_examples: int,
    n_detect: int,
    rng: random.Random,
) -> tuple[list[int], list[int]]:
    """Held-out activating samples and non-activating controls for the detection task."""
    n_pos = n_detect // 2
    positives = ranked[n_examples : n_examples + n_pos]
    n_neg = n_detect - len(positives) if positives else 0
    inactive = scan.inactive_samples(feature).tolist()
    negatives = rng.sample(inactive, min(n_neg, len(inactive)))
    if len(negatives) < n_neg:  # dense feature: fall back to its weakest samples
        taken = set(ranked[: n_examples + n_pos]) | set(negatives)
        weakest = scan.sample_max[:, feature].float().argsort().tolist()
        negatives += [s for s in weakest if s not in taken][: n_neg - len(negatives)]
    return positives, negatives


def export_package(
    store: ActivationStore,
    sae: SAE,
    scan: FeatureScan,
    features: Sequence[int],
    out: str | Path,
    *,
    tokenizer: Tokenizer | None = None,
    load_image: ImageLoader | None = None,
    image_root: str | Path | None = None,
    questions: Sequence[Question] | None = None,
    explanations: Mapping[int, str] | None = None,
    language: str = "en",
    title: str | None = None,
    instructions: str | None = None,
    n_examples: int = 6,
    n_detect: int = 6,
    show_meta: Sequence[str] = (),
    text_key: str | None = None,
    image_size: int = 256,
    seed: int = 0,
    overwrite: bool = False,
) -> ValidationPackage:
    """Write an annotation package for ``features`` to ``out``.

    Args:
        tokenizer: Decodes report tokens (without it tokens show as ids).
        load_image: ``meta -> PIL image`` for a sample, or pass ``image_root`` to read
            ``image_root / meta["image"]``. Without either the package is text-only.
        questions: Defaults to :func:`default_questions` in ``language`` (with the
            explanation question when ``explanations`` are given).
        explanations: ``{feature: text}``, e.g. from autointerp; shown only after the
            annotator described the feature.
        n_examples: Top-activating samples shown with heatmaps.
        n_detect: Items in the detection task (half activating, half not); 0 disables it.
        show_meta: Metadata keys shown next to each example. Leave out labels that would
            give the answer away (or that you are testing, such as the hospital).
        text_key: Metadata key with the report text for detection items; by default the
            decoded text tokens are used.
    """
    out = Path(out)
    if out.exists() and any(out.iterdir()) and not overwrite:
        raise FileExistsError(f"{out} is not empty (pass overwrite=True)")
    out.mkdir(parents=True, exist_ok=True)
    if load_image is None and image_root is not None:
        load_image = path_loader(image_root)
    explanations = dict(explanations or {})
    if questions is None:
        questions = default_questions(language, explanation=bool(explanations))
    ids = [q.id for q in questions]
    if len(set(ids)) != len(ids):
        raise ValueError("Question ids must be unique")
    if "explanation_match" in ids and not explanations:
        raise ValueError("The explanation_match question needs explanations=")
    if len(set(features)) != len(features):
        raise ValueError("Features must be unique")

    rng = random.Random(seed)
    order = list(features)
    rng.shuffle(order)
    width = max(2, len(str(len(order))))
    codes = {f"F{i + 1:0{width}d}": int(f) for i, f in enumerate(order)}
    point = scan.point

    def image_of(meta: Mapping[str, Any]) -> Image.Image | None:
        return load_image(meta) if load_image is not None else None

    page_features, key_examples, key_detection = [], {}, {}
    for code, feature in codes.items():
        values, ranked_t = scan.top_samples(feature, n_examples + n_detect // 2)
        ranked = ranked_t.tolist()
        vmax = float(values[0]) if len(values) else 1.0
        examples = []
        for s in ranked[:n_examples]:
            sa = sample_activations(store, sae, point, s, feature)
            tokens = token_activations(sa, tokenizer)
            image_uri = None
            image = image_of(sa.meta)
            if image is not None:
                # without image rows at this point, the plain image is shown
                with contextlib.suppress(ValueError):
                    image = heatmap_overlay(image, patch_grid(sa), vmax=vmax)
                image_uri = image_data_uri(image, size=image_size)
            examples.append(
                {
                    "image": image_uri,
                    "tokens": tokens_html(tokens, vmax=vmax) if tokens else "",
                    "meta": {k: sa.meta.get(k) for k in show_meta if k in sa.meta},
                }
            )

        detect, truth = [], {}
        if n_detect > 0:
            positives, negatives = _detection_samples(
                scan, feature, ranked, n_examples, n_detect, rng
            )
            items = [(s, True) for s in positives] + [(s, False) for s in negatives]
            rng.shuffle(items)
            for i, (s, active) in enumerate(items, 1):
                sa = sample_activations(store, sae, point, s, feature)
                if text_key is not None:
                    text = str(sa.meta.get(text_key, ""))
                else:
                    text = "".join(t for t, _ in token_activations(sa, tokenizer)).strip()
                image = image_of(sa.meta)
                item_id = f"d{i}"
                detect.append(
                    {
                        "id": item_id,
                        "image": image_data_uri(image, size=image_size) if image else None,
                        "text": text,
                        "meta": {k: sa.meta.get(k) for k in show_meta if k in sa.meta},
                    }
                )
                truth[item_id] = {"sample": int(s), "active": active}

        page_features.append(
            {
                "code": code,
                "explanation": explanations.get(feature),
                "examples": examples,
                "detect": detect,
            }
        )
        key_examples[code] = ranked[:n_examples]
        key_detection[code] = truth

    digest = hashlib.sha1(json.dumps([point, codes, seed]).encode()).hexdigest()[:8]
    package_id = f"{point}-{digest}"
    ui = UI.get(language, UI["en"])
    data = {
        "package_id": package_id,
        "title": title or ui["title"],
        "instructions": instructions or ui["instructions"],
        "ui": ui,
        "questions": [q.to_dict() for q in questions],
        "features": page_features,
    }
    (out / "index.html").write_text(render_page(data), encoding="utf-8")

    with open(out / "answers_template.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["annotator", "item", "question", "value"])
        for code in codes:
            for q in questions:
                writer.writerow(["", code, q.id, ""])

    key = {
        "package_id": package_id,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "point": point,
        "store": str(store.path),
        "sae": dict(sae.cfg.metadata),
        "features": codes,
        "examples": key_examples,
        "detection": key_detection,
        "explanations": {c: explanations[f] for c, f in codes.items() if f in explanations},
        "questions": [q.to_dict() for q in questions],
        "settings": {
            "n_examples": n_examples,
            "n_detect": n_detect,
            "show_meta": list(show_meta),
            "language": language,
            "seed": seed,
        },
    }
    (out / "key.json").write_text(json.dumps(key, indent=2, ensure_ascii=False), encoding="utf-8")
    return ValidationPackage(out, key)
