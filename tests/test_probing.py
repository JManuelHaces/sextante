import torch

from sextante.features import (
    absorption,
    cross_validated_probe,
    fit_logistic,
    sparse_probing,
    stratified_folds,
)


def _toy(n=600, d_sae=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    y = torch.rand(n, generator=g) < 0.3
    acts = torch.rand(n, d_sae, generator=g) * (torch.rand(n, d_sae, generator=g) < 0.2)
    acts[:, 5] = torch.where(y, 2 + torch.rand(n, generator=g), torch.zeros(n))
    return acts, y


def test_folds_are_stratified():
    y = torch.tensor([1] * 10 + [0] * 40).bool()
    fold = stratified_folds(y, 5)
    for f in range(5):
        assert int(y[fold == f].sum()) == 2
        assert int((fold == f).sum()) == 10


def test_sparse_probe_finds_planted_latent():
    acts, y = _toy()
    res = sparse_probing(acts, y, ks=(1, 4))
    assert res.latents[0] == 5
    assert res.scores[1].auroc > 0.99
    assert res.as_dict()["scores"]["4"]["n_positive"] == int(y.sum())


def test_dense_probe_and_direction():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(400, 8, generator=g)
    y = x[:, 2] > 0
    probe = fit_logistic(x, y)
    assert probe.direction.argmax() == 2
    assert cross_validated_probe(x, y).auroc > 0.97


def test_absorption_detects_aligned_latent():
    d_in, d_sae = 4, 6
    decoder = torch.eye(d_sae, d_in) if d_sae <= d_in else torch.zeros(d_sae, d_in)
    decoder[0] = torch.tensor([1.0, 0, 0, 0])  # main latent, along the concept
    decoder[1] = torch.tensor([0.8, 0.6, 0, 0])  # child latent, partly along the concept
    decoder[2] = torch.tensor([0, 0, 1.0, 0])  # unrelated
    direction = torch.tensor([1.0, 0, 0, 0])
    acts = torch.zeros(4, d_sae)
    acts[0, 0] = 1  # parent case: main latent fires
    acts[1, 1] = 1  # child case: main silent, child latent fires -> absorbed
    acts[2, 2] = 1  # main silent, only unrelated latent -> miss, not absorbed
    y = torch.tensor([1, 1, 1, 0]).bool()
    res = absorption(acts, decoder, direction, y, [0])
    assert res.n == 3
    assert res.silent.tolist() == [False, True, True]
    assert res.absorbed.tolist() == [False, True, False]
    assert abs(res.absorption_rate - 1 / 3) < 1e-6
    assert res.absorbing.most_common(1)[0][0] == 1
    child = torch.tensor([0, 1, 0, 0]).bool()
    assert res.rate_on(child) == (1.0, 1)
