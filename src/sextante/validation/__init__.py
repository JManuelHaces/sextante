"""Clinical validation: annotation packages for clinicians, agreement statistics.

Workflow::

    pkg = export_package(store, sae, scan, features, "out/pkg", tokenizer=tok,
                         image_root="data", language="es")
    # send out/pkg/index.html to each annotator; they return answers-*.json
    ann = load_annotations("out/answers")
    summarize(ann, pkg)                    # kappa / alpha per question, human detection
    feature_summary(ann, pkg)              # one row per feature
"""

from .agreement import (
    bootstrap_ci,
    cohen_kappa,
    counts_table,
    fleiss_kappa,
    krippendorff_alpha,
    percent_agreement,
)
from .annotations import (
    DETECTED,
    Annotation,
    Annotations,
    Question,
    default_questions,
    load_annotations,
)
from .evaluate import (
    agreement,
    compare_to_reference,
    consensus,
    detection_scores,
    feature_summary,
    summarize,
)
from .package import ValidationPackage, export_package, path_loader

__all__ = [
    "DETECTED",
    "Annotation",
    "Annotations",
    "Question",
    "ValidationPackage",
    "agreement",
    "bootstrap_ci",
    "cohen_kappa",
    "compare_to_reference",
    "consensus",
    "counts_table",
    "default_questions",
    "detection_scores",
    "export_package",
    "feature_summary",
    "fleiss_kappa",
    "krippendorff_alpha",
    "load_annotations",
    "path_loader",
    "percent_agreement",
    "summarize",
]
