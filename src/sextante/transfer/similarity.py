"""Feature and representation similarity across SAEs, models, languages and modalities.

Three ways to line up two sets of features, depending on what they share:

* Same model and hook point (two SAEs: seeds, sizes, or one per modality):
  :func:`decoder_similarity` compares decoder directions directly (max cosine).
* Different models (MedGemma vs. LLaVA-Med) or different inputs: only the samples are
  shared. :func:`activation_similarity` correlates per-sample feature activations
  (``FeatureScan.sample_max``) over aligned samples, which works whatever the widths
  and tokenizers.
* Whole representations: :func:`linear_cka` between pooled activations of two models.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from ..activations import ActivationStore
from ..sae import SAE
from ..sae.data import RowFilter, _filter


@dataclass
class Matches:
    """Best matches of each feature of A among the features of B.

    ``indices[i, j]`` is the ``j``-th best feature of B for feature ``i`` of A and
    ``values[i, j]`` its similarity.
    """

    indices: Tensor
    values: Tensor

    @property
    def best(self) -> Tensor:
        return self.indices[:, 0]

    @property
    def best_value(self) -> Tensor:
        return self.values[:, 0]

    def mean_max(self, mask: Tensor | None = None) -> float:
        """Mean of the best similarity (MMCS for decoder cosines); ``nan`` rows skipped."""
        v = self.best_value if mask is None else self.best_value[mask]
        v = v[~v.isnan()]
        return float(v.mean()) if v.numel() else float("nan")


def _top_matches(
    a: Tensor, b: Tensor, *, top_k: int, chunk: int, device: torch.device | str | None
) -> Matches:
    """Row-wise top-k of ``a @ b.T`` without materialising the full matrix."""
    device = device or a.device
    b = b.to(device)
    k = min(top_k, b.shape[0])
    values, indices = [], []
    for start in range(0, a.shape[0], chunk):
        sim = a[start : start + chunk].to(device) @ b.T
        v, i = sim.topk(k, dim=1)
        values.append(v.cpu())
        indices.append(i.cpu())
    return Matches(torch.cat(indices), torch.cat(values))


@torch.no_grad()
def decoder_similarity(
    sae_a: SAE,
    sae_b: SAE,
    *,
    top_k: int = 1,
    chunk: int = 4096,
    device: torch.device | str | None = None,
) -> Matches:
    """Cosine similarity between decoder directions of two SAEs on the same space.

    ``Matches.mean_max()`` is the mean max cosine similarity (MMCS) used to compare SAE
    runs. Both SAEs must read the same hook point of the same model.
    """
    if sae_a.d_in != sae_b.d_in:
        raise ValueError(
            f"Decoders live in different spaces (d_in {sae_a.d_in} vs {sae_b.d_in}); "
            "use activation_similarity for different models"
        )
    a = sae_a.W_dec.float()
    b = sae_b.W_dec.float()
    a = a / a.norm(dim=1, keepdim=True).clamp_min(1e-8)
    b = b / b.norm(dim=1, keepdim=True).clamp_min(1e-8)
    return _top_matches(a, b, top_k=top_k, chunk=chunk, device=device)


def _standardize(x: Tensor) -> tuple[Tensor, Tensor]:
    """Columns to zero mean and unit norm; constant columns are flagged."""
    x = x.float()
    x = x - x.mean(0, keepdim=True)
    norm = x.norm(dim=0, keepdim=True)
    constant = (norm < 1e-8).squeeze(0)
    return x / norm.clamp_min(1e-8), constant


@torch.no_grad()
def activation_similarity(
    acts_a: Tensor,
    acts_b: Tensor,
    *,
    top_k: int = 1,
    chunk: int = 4096,
    device: torch.device | str | None = None,
) -> Matches:
    """Pearson correlation between feature columns of ``[n, d_a]`` and ``[n, d_b]``.

    Rows must be aligned (row ``i`` is the same sample, or its pair, in both). Use
    ``FeatureScan.sample_max`` for SAE features. Features that never vary over these
    samples get ``nan`` similarity and match index ``-1``.
    """
    if acts_a.shape[0] != acts_b.shape[0]:
        raise ValueError("acts_a and acts_b need the same number of (aligned) rows")
    a, const_a = _standardize(acts_a)
    b, const_b = _standardize(acts_b)
    keep_b = (~const_b).nonzero(as_tuple=True)[0]  # constant B columns can never match
    k = min(top_k, max(len(keep_b), 1))
    if len(keep_b) == 0:
        matches = Matches(
            torch.full((a.shape[1], k), -1, dtype=torch.long),
            torch.full((a.shape[1], k), float("nan")),
        )
    else:
        matches = _top_matches(
            a.T.contiguous(), b[:, keep_b].T.contiguous(), top_k=k, chunk=chunk, device=device
        )
        matches.indices = keep_b[matches.indices]
    matches.values[const_a] = float("nan")
    matches.indices[const_a] = -1
    return matches


def linear_cka(x: Tensor, y: Tensor) -> float:
    """Linear centered kernel alignment between ``[n, d_x]`` and ``[n, d_y]``.

    Invariant to rotations and isotropic scaling, so it compares representations of
    different widths (Kornblith et al., 2019). 1 means identical up to those.
    """
    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y need the same number of rows")
    x = x.double() - x.double().mean(0)
    y = y.double() - y.double().mean(0)
    cross = (x.T @ y).norm() ** 2
    denom = (x.T @ x).norm() * (y.T @ y).norm()
    return float(cross / denom) if denom > 0 else float("nan")


@torch.no_grad()
def pooled_activations(
    store: ActivationStore,
    point: str,
    *,
    pool: str = "mean",
    rows: RowFilter = "all",
    samples: Sequence[int] | None = None,
    exclude_bos: bool = True,
) -> Tensor:
    """One vector per sample: the mean (or max) of its rows at ``point``.

    ``rows`` keeps only image or text rows; ``exclude_bos`` skips each sample's BOS row.
    Samples with no kept rows get zeros.
    """
    if pool not in ("mean", "max"):
        raise ValueError("pool must be 'mean' or 'max'")
    n = store.manifest["n_samples"]
    d = store.d(point)
    total = torch.zeros(n, d, dtype=torch.float64)
    count = torch.zeros(n, dtype=torch.long)
    peak = torch.full((n, d), float("-inf"))
    for shard in store.iter_shards(point):
        shard = _filter(shard, rows, exclude_bos)
        if not len(shard):
            continue
        acts = shard.acts.float()
        idx = shard.sample_idx.long()
        if pool == "mean":
            total.index_add_(0, idx, acts.double())
            count.index_add_(0, idx, torch.ones_like(idx))
        else:
            peak.scatter_reduce_(0, idx[:, None].expand_as(acts), acts, "amax")
    if pool == "mean":
        out = (total / count.clamp_min(1)[:, None]).float()
    else:
        out = torch.where(peak.isinf(), torch.zeros_like(peak), peak)
    return out if samples is None else out[list(samples)]
