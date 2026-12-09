import math

import pytest
import torch

from sextante import extract
from sextante.features import FeatureScan
from sextante.sae import SAE, SAEConfig
from sextante.transfer import (
    activation_similarity,
    align_samples,
    decoder_similarity,
    linear_cka,
    match_features,
    mutual_matches,
    pair_samples,
    paired_feature_table,
    pooled_activations,
)
from tests.conftest import gemma3_batch


def make_scan(sample_max: torch.Tensor) -> FeatureScan:
    d = sample_max.shape[1]
    zeros = torch.zeros(d)
    return FeatureScan("llm.1", sample_max, zeros.long(), zeros, zeros, zeros.long(), 0, 0, {})


def test_decoder_similarity_recovers_permutation():
    torch.manual_seed(0)
    a = SAE(SAEConfig(d_in=16, d_sae=40, k=4))
    b = SAE(SAEConfig(d_in=16, d_sae=40, k=4))
    perm = torch.randperm(40)
    with torch.no_grad():
        b.W_dec.copy_(a.W_dec[perm] * 3.0)  # scale must not matter
    m = decoder_similarity(a, b, top_k=3, chunk=7)
    assert m.indices.shape == (40, 3)
    assert torch.equal(m.best, perm.argsort())
    torch.testing.assert_close(m.best_value, torch.ones(40))
    assert m.mean_max() == pytest.approx(1.0)
    assert (m.values[:, 0] >= m.values[:, 1]).all()
    with pytest.raises(ValueError, match="activation_similarity"):
        decoder_similarity(a, SAE(SAEConfig(d_in=8, d_sae=40, k=4)))


def test_activation_similarity():
    torch.manual_seed(0)
    a = torch.rand(200, 30)
    perm = torch.randperm(30)
    b = torch.cat([a[:, perm] * 5 + 2, torch.full((200, 1), 3.0)], dim=1)  # + constant col
    a[:, 4] = 0.0  # feature that never fires on these samples
    m = activation_similarity(a, b, top_k=2, chunk=8)
    inverse = perm.argsort()
    for i in range(30):
        if i == 4:
            assert m.indices[i, 0] == -1 and math.isnan(m.values[i, 0])
        else:
            assert m.indices[i, 0] == inverse[i]
            assert m.values[i, 0] == pytest.approx(1.0, abs=1e-5)
    assert (m.indices != 30).all()  # the constant column never matches
    assert m.mean_max() == pytest.approx(1.0, abs=1e-5)  # nan rows skipped
    none = activation_similarity(a, torch.ones(200, 3))
    assert (none.indices == -1).all() and none.values.isnan().all()
    with pytest.raises(ValueError):
        activation_similarity(a, b[:10])


def test_linear_cka():
    torch.manual_seed(0)
    x = torch.randn(300, 12)
    q, _ = torch.linalg.qr(torch.randn(12, 12))
    assert linear_cka(x, 2.5 * x @ q) == pytest.approx(1.0)
    assert linear_cka(x, torch.randn(300, 20)) < 0.2
    assert linear_cka(x, x[:, :6]) < 1
    with pytest.raises(ValueError):
        linear_cka(x, x[:10])


def test_pooled_activations(tmp_path, tiny_gemma3):
    batches = [gemma3_batch([[5, 6, 7], [8, 9], [10]], seed=1)]
    store = extract(tiny_gemma3, batches, tmp_path / "s", ["llm.1"], dtype=torch.float32)
    rows = store.load("llm.1")
    mean = pooled_activations(store, "llm.1", rows="image")
    peak = pooled_activations(store, "llm.1", pool="max", rows="text", samples=[2, 0])
    for s in range(3):
        sel = (rows.sample_idx == s) & rows.is_image
        torch.testing.assert_close(mean[s], rows.acts[sel].mean(0))
    for out_i, s in enumerate([2, 0]):
        sel = (rows.sample_idx == s) & ~rows.is_image & (rows.position != 0)  # no BOS
        torch.testing.assert_close(peak[out_i], rows.acts[sel].max(0).values)
    with pytest.raises(ValueError):
        pooled_activations(store, "llm.1", pool="median")


def test_pair_and_align_samples():
    samples = [
        {"image": "a", "lang": "en", "id": 1},
        {"image": "a", "lang": "es", "id": 2},
        {"image": "b", "lang": "es", "id": 3},
        {"image": "c", "lang": "en", "id": 4},
        {"image": "b", "lang": "en", "id": 5},
        {"lang": "en"},
    ]
    assert pair_samples(samples) == [(0, 1), (4, 2)]
    assert pair_samples(samples, values=("es", "en")) == [(1, 0), (2, 4)]
    other = [{"id": 5}, {"id": 9}, {"id": 1}, {"id": 1}]
    assert align_samples(samples, other) == ([0, 4], [2, 0])


def test_paired_feature_table():
    torch.manual_seed(0)
    n = 100
    base = torch.rand(n)
    en, es = torch.zeros(n, 5), torch.zeros(n, 5)
    en[:, 0], es[:, 0] = base, base * 0.9  # shared: same images in both languages
    en[:, 1] = torch.rand(n)  # English only
    es[:, 2] = torch.rand(n)  # Spanish only
    en[0, 3] = 1.0  # rare
    en[:, 4], es[:, 4] = torch.rand(n), torch.rand(n)  # both, unrelated samples
    scan = make_scan(torch.cat([en, es]))
    pairs = [(i, n + i) for i in range(n)]
    rows = paired_feature_table(scan, pairs, min_frequency=0.05)
    assert [r["label"] for r in rows] == ["shared", "en-only", "es-only", "rare", ""]
    assert rows[0]["corr"] == pytest.approx(1.0)
    assert rows[1]["selectivity"] == 1.0 and rows[2]["selectivity"] == -1.0
    assert rows[1]["freq:en"] == pytest.approx(1.0) and rows[1]["freq:es"] == 0.0
    assert paired_feature_table(scan, pairs, names=("a", "b"))[1]["label"] == "a-only"
    with pytest.raises(ValueError):
        paired_feature_table(scan, [])


def test_match_features_and_mutual():
    torch.manual_seed(0)
    a = torch.rand(80, 6)
    b = torch.cat([a[:, [2, 0, 1]], torch.rand(80, 2)], dim=1)  # B has a's 2, 0, 1 + noise
    scan_a, scan_b = make_scan(a), make_scan(torch.cat([torch.rand(5, 5), b]))
    idx_b = list(range(5, 85))
    ab = match_features(scan_a, scan_b, idx_b=idx_b)
    ba = match_features(scan_b, scan_a, idx_a=idx_b)
    mutual = mutual_matches(ab, ba, min_similarity=0.99)
    assert {(m["a"], m["b"]) for m in mutual} == {(2, 0), (0, 1), (1, 2)}
    assert all(m["similarity"] == pytest.approx(1.0, abs=1e-5) for m in mutual)
