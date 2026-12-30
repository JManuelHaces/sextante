"""Sparse probing and feature absorption, measured per sample.

Both take one value per sample and latent (``FeatureScan.sample_max``) and one binary
label per sample (a finding), so they run on any store and SAE once it has been scanned.

:func:`sparse_probing`
    How well do the best ``k`` latents (k = 1 ... 16) predict a label? Latents are ranked
    by the difference of class means on the training folds only, then an L2 logistic
    regression on those ``k`` latents is scored on the held-out fold (Gurnee et al., 2023;
    Gao et al., 2024; Kantamneni et al., 2025). :func:`cross_validated_probe` with every
    column gives the dense ceiling to compare against.

:func:`absorption`
    Chanin et al. (2024), *A is for Absorption*, adapted to samples. A logistic probe on
    the model's own pooled activations gives the concept's direction. The concept's main
    latents are the ones the sparse probe picks first. On positive samples the probe
    recognises but where every main latent stays silent, the concept counts as absorbed
    when other active latents whose decoder points along the probe direction carry at
    least ``min_fraction`` of the sample's projection onto it. For hierarchical findings
    (effusion and bilateral effusion), compare the rate on the child's samples with the
    rate on the parent's other samples.

Caveat: ``sample_max`` is the maximum over a sample's rows, so the projection used for
absorption mixes rows; it is an approximation of the token-level metric.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import Tensor

from .stats import auroc


@dataclass
class LogisticProbe:
    """Logistic regression fitted on standardised columns."""

    mean: Tensor
    std: Tensor
    weight: Tensor
    bias: Tensor

    def logits(self, x: Tensor) -> Tensor:
        return ((x.double() - self.mean) / self.std) @ self.weight + self.bias

    @property
    def direction(self) -> Tensor:
        """Unit vector of the decision boundary's normal in the original (raw) units."""
        w = self.weight / self.std
        return (w / w.norm().clamp_min(1e-12)).float()


def fit_logistic(
    x: Tensor, y: Tensor, *, l2: float = 1e-3, max_iter: int = 200, balanced: bool = True
) -> LogisticProbe:
    """L2-regularised logistic regression (L-BFGS, float64) on standardised ``x [n, d]``.

    ``balanced`` weights the classes inversely to their frequency, so a rare finding is
    not ignored.
    """
    x, y = x.double(), y.double()
    mean = x.mean(0)
    std = x.std(0).nan_to_num(0.0).clamp_min(1e-8)
    z = (x - mean) / std
    n_pos = float(y.sum())
    pos_weight = torch.tensor(
        (len(y) - n_pos) / max(n_pos, 1.0), dtype=torch.float64, device=x.device
    )
    pw = float(pos_weight) if balanced else 1.0
    coef = y * pw + (1 - y)  # d loss / d logit = sigmoid * coef - pw * y
    w = torch.zeros(z.shape[1], dtype=torch.float64, device=x.device, requires_grad=True)
    b = torch.zeros((), dtype=torch.float64, device=x.device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure() -> Tensor:
        # analytic gradient (no autograd), so probes can run in forked worker processes
        with torch.no_grad():
            s = z @ w + b
            loss = (
                F.binary_cross_entropy_with_logits(
                    s, y, pos_weight=pos_weight if balanced else None
                )
                + 0.5 * l2 * w.pow(2).sum()
            )
            g = (torch.sigmoid(s) * coef - pw * y) / len(y)
            w.grad = z.T @ g + l2 * w
            b.grad = g.sum().reshape(())
        return loss

    opt.step(closure)
    return LogisticProbe(mean, std, w.detach(), b.detach())


def rank_latents(x: Tensor, y: Tensor) -> Tensor:
    """Columns of ``x`` sorted by mean on positives minus mean on negatives (descending)."""
    y = y.bool()
    diff = x[y].double().mean(0) - x[~y].double().mean(0)
    return diff.nan_to_num(float("-inf")).argsort(descending=True)


def stratified_folds(y: Tensor, folds: int, seed: int = 0) -> Tensor:
    """Fold index (0 ... folds-1) per sample, with positives spread evenly."""
    y = y.bool()
    if min(int(y.sum()), int((~y).sum())) < folds:
        raise ValueError(f"Need at least {folds} positive and {folds} negative samples")
    g = torch.Generator().manual_seed(seed)
    fold = torch.empty(len(y), dtype=torch.long)
    for cls in (y, ~y):
        idx = cls.nonzero(as_tuple=True)[0]
        idx = idx[torch.randperm(len(idx), generator=g)]
        fold[idx] = torch.arange(len(idx)) % folds
    return fold


def _balanced_accuracy(pred: Tensor, y: Tensor) -> float:
    y, pred = y.bool(), pred.bool()
    tpr = (pred & y).sum() / y.sum().clamp_min(1)
    tnr = (~pred & ~y).sum() / (~y).sum().clamp_min(1)
    return float((tpr + tnr) / 2)


def _score(scores: Tensor, y: Tensor) -> tuple[float, float]:
    return float(auroc(scores[:, None], y)[0]), _balanced_accuracy(scores > 0, y)


@dataclass
class ProbeScores:
    """Cross-validated scores: mean and standard deviation over folds."""

    auroc: float
    auroc_std: float
    balanced_accuracy: float
    n_positive: int
    n_samples: int

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def cross_validated_probe(
    x: Tensor, y: Tensor, *, folds: int = 5, seed: int = 0, l2: float = 1e-3
) -> ProbeScores:
    """Logistic probe on every column of ``x`` (e.g. pooled residual activations)."""
    y = y.bool()
    fold = stratified_folds(y, folds, seed)
    au, ba = [], []
    for f in range(folds):
        tr, te = fold != f, fold == f
        probe = fit_logistic(x[tr], y[tr], l2=l2)
        a, b = _score(probe.logits(x[te]), y[te])
        au.append(a)
        ba.append(b)
    t = torch.tensor(au)
    return ProbeScores(
        float(t.mean()), float(t.std()), float(torch.tensor(ba).mean()), int(y.sum()), len(y)
    )


@dataclass
class SparseProbeResult:
    """:func:`sparse_probing` output: scores per ``k`` and the latents ranked on all data."""

    ks: list[int]
    scores: dict[int, ProbeScores]
    latents: list[int]

    def as_dict(self) -> dict:
        return {
            "ks": self.ks,
            "latents": self.latents,
            "scores": {str(k): s.as_dict() for k, s in self.scores.items()},
        }


def sparse_probing(
    sample_acts: Tensor,
    y: Tensor,
    ks: Sequence[int] = (1, 2, 4, 8, 16),
    *,
    folds: int = 5,
    seed: int = 0,
    l2: float = 1e-3,
) -> SparseProbeResult:
    """k-sparse probes on SAE latents (``sample_acts [n, d_sae]``), cross-validated.

    Latent selection happens inside each training fold, so the held-out score is honest.
    ``latents`` (ranked on all samples) are the ones to inspect or to use as main latents.
    """
    y = y.bool()
    x = sample_acts.float()
    fold = stratified_folds(y, folds, seed)
    per_k: dict[int, tuple[list[float], list[float]]] = {k: ([], []) for k in ks}
    for f in range(folds):
        tr, te = fold != f, fold == f
        order = rank_latents(x[tr], y[tr])
        for k in ks:
            cols = order[:k]
            probe = fit_logistic(x[tr][:, cols], y[tr], l2=l2)
            a, b = _score(probe.logits(x[te][:, cols]), y[te])
            per_k[k][0].append(a)
            per_k[k][1].append(b)
    scores = {
        k: ProbeScores(
            float(torch.tensor(a).mean()),
            float(torch.tensor(a).std()),
            float(torch.tensor(b).mean()),
            int(y.sum()),
            len(y),
        )
        for k, (a, b) in per_k.items()
    }
    return SparseProbeResult(list(ks), scores, rank_latents(x, y)[: max(ks)].tolist())


@dataclass
class AbsorptionResult:
    """:func:`absorption` output.

    Attributes:
        positives: Sample indices counted (positive and recognised by the probe).
        silent: Mask over ``positives``: every main latent is inactive.
        absorbed: Mask over ``positives``: silent and taken over by aligned latents.
        absorbing: How often each latent was the largest absorber.
    """

    main_latents: list[int]
    positives: Tensor
    silent: Tensor
    absorbed: Tensor
    absorbed_fraction: Tensor
    absorbing: Counter = field(default_factory=Counter)

    @property
    def n(self) -> int:
        return len(self.positives)

    @property
    def miss_rate(self) -> float:
        return float(self.silent.float().mean()) if self.n else float("nan")

    @property
    def absorption_rate(self) -> float:
        return float(self.absorbed.float().mean()) if self.n else float("nan")

    def rate_on(self, mask: Tensor) -> tuple[float, int]:
        """``(absorption rate, n)`` restricted to samples where ``mask [n_samples]`` holds."""
        keep = mask.bool()[self.positives]
        n = int(keep.sum())
        return (float(self.absorbed[keep].float().mean()) if n else float("nan")), n

    def as_dict(self) -> dict:
        return {
            "main_latents": self.main_latents,
            "n": self.n,
            "miss_rate": self.miss_rate,
            "absorption_rate": self.absorption_rate,
            "absorbing": dict(self.absorbing.most_common(10)),
        }


@torch.no_grad()
def absorption(
    sample_acts: Tensor,
    decoder: Tensor,
    direction: Tensor,
    y: Tensor,
    main_latents: Sequence[int],
    *,
    probe_scores: Tensor | None = None,
    cos_threshold: float = 0.1,
    min_fraction: float = 0.4,
) -> AbsorptionResult:
    """Absorption of one concept by the SAE.

    Args:
        sample_acts: ``[n, d_sae]`` per-sample latent activations (``FeatureScan.sample_max``).
        decoder: ``[d_sae, d_in]`` decoder rows (``sae.W_dec``).
        direction: ``[d_in]`` concept direction (``LogisticProbe.direction`` fitted on the
            model's pooled activations).
        y: ``[n]`` concept labels.
        main_latents: The concept's own latents (first latents of :func:`sparse_probing`).
        probe_scores: ``[n]`` probe logits; when given, only positives with a positive
            score count (the concept must be readable from the model to be absorbed).
        cos_threshold: Minimum cosine between an absorbing latent's decoder row and
            ``direction``. Random directions in ``d_in = 2560`` have cosines of about
            ``1 / sqrt(d_in) = 0.02``; 0.1 is five times that.
        min_fraction: Share of the sample's positive projection onto ``direction`` that
            the aligned latents must carry.
    """
    y = y.bool()
    keep = y if probe_scores is None else y & (probe_scores > 0)
    positives = keep.nonzero(as_tuple=True)[0]
    acts = sample_acts[positives].float()
    dec = decoder.float().to(acts.device)
    d = direction.float().to(acts.device)
    d = d / d.norm().clamp_min(1e-12)
    proj = dec @ d  # [d_sae]: projection of one unit of each latent onto the direction
    cos = proj / dec.norm(dim=1).clamp_min(1e-12)
    main = torch.as_tensor(list(main_latents), dtype=torch.long)
    silent = (acts[:, main] <= 0).all(1)
    contrib = (acts * proj).clamp_min(0)  # [n_pos, d_sae], positive pushes only
    aligned = cos >= cos_threshold
    aligned[main] = False
    aligned_contrib = contrib * aligned
    fraction = aligned_contrib.sum(1) / contrib.sum(1).clamp_min(1e-12)
    absorbed = silent & (fraction >= min_fraction)
    top = aligned_contrib[absorbed].argmax(1).tolist() if absorbed.any() else []
    return AbsorptionResult(
        main_latents=main.tolist(),
        positives=positives.cpu(),
        silent=silent.cpu(),
        absorbed=absorbed.cpu(),
        absorbed_fraction=fraction.cpu(),
        absorbing=Counter(top),
    )
