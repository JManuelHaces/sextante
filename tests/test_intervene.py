import math

import pytest
import torch

from sextante import capture
from sextante.intervene import (
    AblateFeatures,
    AddDirection,
    ClampFeatures,
    Compose,
    Condition,
    KeywordFindings,
    Lambda,
    ProjectOut,
    SteerFeatures,
    feature_directions,
    finding_scores,
    generate,
    intervene,
    llm_findings,
    next_token_logprobs,
    run_conditions,
)
from sextante.sae import SAE, SAEConfig
from tests.conftest import IMAGE_TOKEN, gemma3_batch, llava_batch

HIDDEN = 32


@pytest.fixture(scope="module")
def sae():
    torch.manual_seed(0)
    sae = SAE(SAEConfig(d_in=HIDDEN, d_sae=64, k=8))
    with torch.no_grad():
        sae.b_enc.normal_(0, 0.5)
        sae.input_scale.fill_(2.0)  # make sure raw/scaled spaces are not confused
    return sae.eval()


# -- edits on plain tensors -------------------------------------------------------------
def test_steer_features_adds_decoder_rows(sae):
    acts = torch.randn(5, HIDDEN)
    out = SteerFeatures(sae, [3, 7], alpha=[2.0, -1.0])(acts)
    expected = acts + (2.0 * sae.W_dec[3] - 1.0 * sae.W_dec[7]) / 2.0
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(feature_directions(sae, 3), sae.W_dec[[3]] / 2.0)
    with pytest.raises(ValueError):
        SteerFeatures(sae, [1, 2], alpha=[1.0])


def test_clamp_and_ablate_are_error_preserving(sae):
    torch.manual_seed(1)
    acts = torch.randn(50, HIDDEN) * 3
    with torch.no_grad():
        latents = sae.encode(acts)
    f = int((latents > 0).sum(0).argmax())  # a feature that fires on several rows
    out = AblateFeatures(sae, f)(acts)
    expected = acts - latents[:, [f]] * sae.W_dec[f] / 2.0
    torch.testing.assert_close(out, expected)
    # the rest of the activation, including the SAE error, is untouched
    error = acts - sae.reconstruct(acts)
    torch.testing.assert_close(
        out - (sae.decode(latents) - latents[:, [f]] * sae.W_dec[f] / 2.0), error
    )

    clamped = ClampFeatures(sae, {f: 5.0})(acts)
    torch.testing.assert_close(clamped, acts + (5.0 - latents[:, [f]]) * sae.W_dec[f] / 2.0)
    only = ClampFeatures(sae, {f: 5.0}, only_active=True)(acts)
    off = latents[:, f] == 0
    assert off.any() and torch.equal(only[off], acts[off])
    torch.testing.assert_close(only[~off], clamped[~off])


def test_project_out_compose_lambda():
    d = torch.randn(HIDDEN)
    acts = torch.randn(4, HIDDEN)
    out = ProjectOut(d)(acts)
    torch.testing.assert_close(out @ (d / d.norm()), torch.zeros(4), atol=1e-5, rtol=0)
    both = AddDirection(d, 2.0) + Lambda(lambda a: a * 0.5)
    assert isinstance(both, Compose) and len((both + ProjectOut(d)).edits) == 3
    torch.testing.assert_close(both(acts), (acts + 2.0 * d) * 0.5)


# -- intervene on a real (tiny) model ---------------------------------------------------
TEXTS = [[5, 6, 7], [8, 9]]


def edited_vs_clean(model, point, positions, edit):
    batch = gemma3_batch(TEXTS)
    with torch.no_grad(), capture(model, [point]) as clean:
        model(**batch)
    with torch.no_grad():
        with intervene(model, {point: edit}, positions=positions), capture(model, [point]) as ed:
            model(**batch)
    changed = (ed[point] - clean[point]).abs().amax(-1) > 1e-6
    return batch, changed


@pytest.mark.parametrize("positions", ["all", "image", "text", "prompt", "generated"])
def test_positions_on_llm_point(tiny_gemma3, positions):
    edit = AddDirection(torch.ones(HIDDEN), 1.0)
    batch, changed = edited_vs_clean(tiny_gemma3, "llm.1", positions, edit)
    is_image = batch["input_ids"] == IMAGE_TOKEN
    expected = {
        "all": torch.ones_like(is_image),
        "prompt": torch.ones_like(is_image),
        "image": is_image,
        "text": ~is_image,
        "generated": torch.zeros_like(is_image),
    }[positions]
    assert torch.equal(changed, expected)


def test_image_positions_on_llava(tiny_llava):
    batch = llava_batch(TEXTS)
    with torch.no_grad(), capture(tiny_llava, ["llm.1"]) as clean:
        tiny_llava(**batch)
    edit = {"llm.1": AddDirection(torch.ones(HIDDEN), 1.0)}
    with torch.no_grad():
        with intervene(tiny_llava, edit, positions="image"), capture(tiny_llava, ["llm.1"]) as ed:
            tiny_llava(**batch)
    changed = (ed["llm.1"] - clean["llm.1"]).abs().amax(-1) > 1e-6
    assert torch.equal(changed, batch["input_ids"] == IMAGE_TOKEN)


def test_positions_on_projector(tiny_gemma3):
    edit = AddDirection(torch.ones(HIDDEN), 1.0)
    assert edited_vs_clean(tiny_gemma3, "projector", "image", edit)[1].all()
    assert not edited_vs_clean(tiny_gemma3, "projector", "text", edit)[1].any()


def test_hooks_removed_and_bad_positions(tiny_gemma3):
    before = (len(tiny_gemma3._forward_pre_hooks), len(tiny_gemma3._forward_pre_hooks_with_kwargs))
    with intervene(tiny_gemma3, {"llm.1": Lambda(lambda a: a)}):
        pass
    after = (len(tiny_gemma3._forward_pre_hooks), len(tiny_gemma3._forward_pre_hooks_with_kwargs))
    assert before == after
    with pytest.raises(ValueError), intervene(tiny_gemma3, {}, positions="nope"):
        pass


def test_generated_positions_during_generate(tiny_gemma3):
    batch = gemma3_batch(TEXTS)
    edit = AddDirection(torch.ones(HIDDEN), 3.0)

    def run(positions):
        with (
            torch.no_grad(),
            intervene(
                tiny_gemma3, {"llm.0": edit} if positions else {}, positions=positions or "all"
            ),
            capture(tiny_gemma3, ["llm.0"], accumulate=True) as cache,
        ):
            tiny_gemma3.generate(**batch, max_new_tokens=3, do_sample=False)
        return cache["llm.0"]

    clean, gen, prompt = run(None), run("generated"), run("prompt")
    assert len(clean) == len(gen) == 3  # prefill + 2 decode steps
    torch.testing.assert_close(gen[0], clean[0])  # prompt untouched
    assert not torch.allclose(gen[1], clean[1])  # decode steps edited
    assert not torch.allclose(prompt[0], clean[0])


class FakeTokenizer:
    def decode(self, ids, skip_special_tokens=True):
        return " ".join(f"t{i}" for i in ids)


def test_generate_and_logprobs(tiny_gemma3):
    batch = gemma3_batch(TEXTS)
    ids = generate(tiny_gemma3, batch, max_new_tokens=4)
    assert len(ids) == 2 and all(len(x) == 4 for x in ids)
    assert generate(tiny_gemma3, batch, max_new_tokens=4) == ids  # greedy: deterministic
    texts = generate(tiny_gemma3, {**batch, "meta": [{}, {}]}, tokenizer=FakeTokenizer())
    assert texts[0].startswith(f"t{ids[0][0]}")

    lp = next_token_logprobs(tiny_gemma3, batch, [3, 4, 5])
    assert lp.shape == (2, 3) and (lp <= 0).all()
    push = {"llm.1": AddDirection(torch.randn(HIDDEN), 20.0)}
    assert not torch.allclose(lp, next_token_logprobs(tiny_gemma3, batch, [3, 4, 5], push))


# -- hallucination metrics --------------------------------------------------------------
def test_keyword_findings_en_es():
    kf = KeywordFindings()
    assert kf("Small left pleural effusion. No pneumothorax.") == {"pleural_effusion"}
    assert kf("No cardiomegaly or effusion, but there is a right lower lobe opacity.") == {
        "opacity"
    }
    assert kf("Derrame pleural derecho. Sin neumotórax ni cardiomegalia.") == {"pleural_effusion"}
    assert kf("Se observa NEUMOTÓRAX apical izquierdo") == {"pneumothorax"}
    assert kf("Lungs are clear.") == set()
    assert kf.mentions("No pneumothorax.") == {"pneumothorax": False}
    custom = KeywordFindings({"drusen": ("drusen", "drusas")})
    assert custom("Multiple drusas maculares.") == {"drusen"}


def test_finding_scores():
    refs = ["Cardiomegaly. Small effusion.", "No acute findings.", "Pneumothorax."]
    gens = ["Cardiomegaly.", "Large effusion.", "Pneumothorax and nodule."]
    s = finding_scores(gens, refs)
    # asserted: {card}, {eff}, {ptx, nodule}; refs: {card, eff}, {}, {ptx}
    assert s["precision"] == pytest.approx(2 / 4) and s["recall"] == pytest.approx(2 / 3)
    assert s["hallucination_rate"] == pytest.approx(0.5)
    assert s["omission_rate"] == pytest.approx(1 / 3)
    assert s["reports_with_hallucination"] == pytest.approx(2 / 3)
    assert s["per_report"][2]["hallucinated"] == ["nodule_mass"]
    empty = finding_scores(["Clear."], ["Clear."])
    assert math.isnan(empty["hallucination_rate"]) and empty["reports_with_hallucination"] == 0
    with pytest.raises(ValueError):
        finding_scores(["a"], [])


def test_llm_findings():
    prompts = []

    def llm(prompt):
        prompts.append(prompt)
        return 'Sure: ["edema", "made-up"]'

    extract = llm_findings(llm, ["edema", "effusion"])
    assert extract("Mild edema.") == {"edema"}
    assert "Mild edema." in prompts[0] and "edema, effusion" in prompts[0]
    assert llm_findings(lambda p: "none", ["edema"])("x") == set()


def test_run_conditions(tiny_gemma3, sae):
    batch = gemma3_batch(TEXTS)
    batch["meta"] = [{"report": "Cardiomegaly."}, {"report": "No effusion."}]
    tok = FakeTokenizer()
    results = run_conditions(
        tiny_gemma3,
        [batch],
        {
            "baseline": None,
            "steer": Condition({"llm.1": AddDirection(torch.randn(HIDDEN), 50.0)}, "image"),
            "plain": {"llm.1": Lambda(lambda a: a)},
        },
        tokenizer=tok,
        max_new_tokens=3,
    )
    assert set(results) == {"baseline", "steer", "plain", "references"}
    assert results["references"]["texts"] == ["Cardiomegaly.", "No effusion."]
    assert results["plain"]["texts"] == results["baseline"]["texts"]
    assert results["steer"]["texts"] != results["baseline"]["texts"]
    assert results["baseline"]["recall"] == 0.0  # random tokens assert no findings
    with pytest.raises(ValueError, match="reference"):
        run_conditions(tiny_gemma3, [gemma3_batch(TEXTS)], {"b": None}, tokenizer=tok)
