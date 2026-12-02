"""Interventions: steer, clamp and ablate SAE features while the model writes a report.

Example::

    from sextante.intervene import AblateFeatures, Condition, run_conditions

    results = run_conditions(model, gen_batches, {
        "baseline": None,
        "no-marker": Condition({"llm.12": AblateFeatures(sae, [5007])}, positions="image"),
    }, tokenizer=processor)
    results["no-marker"]["hallucination_rate"]
"""

from .edits import (
    AblateFeatures,
    AddDirection,
    ClampFeatures,
    Compose,
    Edit,
    Lambda,
    ProjectOut,
    SteerFeatures,
    feature_directions,
    generate,
    intervene,
    next_token_logprobs,
)
from .metrics import (
    CHEST_XRAY_FINDINGS,
    NEGATION_CUES,
    KeywordFindings,
    finding_scores,
    llm_findings,
)
from .run import Condition, run_conditions

__all__ = [
    "CHEST_XRAY_FINDINGS",
    "NEGATION_CUES",
    "AblateFeatures",
    "AddDirection",
    "ClampFeatures",
    "Compose",
    "Condition",
    "Edit",
    "KeywordFindings",
    "Lambda",
    "ProjectOut",
    "SteerFeatures",
    "feature_directions",
    "finding_scores",
    "generate",
    "intervene",
    "llm_findings",
    "next_token_logprobs",
    "run_conditions",
]
