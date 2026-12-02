"""Transfer: compare features across languages, architectures and modalities.

* EN vs. ES (same model and SAE, paired reports): :func:`pair_samples` +
  :func:`paired_feature_table` label each feature shared / en-only / es-only.
* Two models on the same images (MedGemma vs. LLaVA-Med): :func:`align_samples` +
  :func:`match_features` (activation correlation) + :func:`mutual_matches`;
  :func:`linear_cka` on :func:`pooled_activations` for whole representations.
* Two SAEs on the same point (two modalities, seeds or sizes):
  :func:`decoder_similarity` (``Matches.mean_max()`` is the MMCS).
"""

from .paired import (
    align_samples,
    match_features,
    mutual_matches,
    pair_samples,
    paired_feature_table,
)
from .similarity import (
    Matches,
    activation_similarity,
    decoder_similarity,
    linear_cka,
    pooled_activations,
)

__all__ = [
    "Matches",
    "activation_similarity",
    "align_samples",
    "decoder_similarity",
    "linear_cka",
    "match_features",
    "mutual_matches",
    "pair_samples",
    "paired_feature_table",
    "pooled_activations",
]
