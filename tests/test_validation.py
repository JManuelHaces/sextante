import csv
import json
import math
import re

import numpy as np
import pytest
import torch
from PIL import Image

from sextante import extract
from sextante.features import scan_features
from sextante.sae import SAE, SAEConfig
from sextante.validation import (
    DETECTED,
    Annotation,
    Annotations,
    Question,
    ValidationPackage,
    agreement,
    bootstrap_ci,
    cohen_kappa,
    compare_to_reference,
    consensus,
    counts_table,
    default_questions,
    detection_scores,
    export_package,
    feature_summary,
    fleiss_kappa,
    krippendorff_alpha,
    load_annotations,
    percent_agreement,
    summarize,
)
from tests.conftest import gemma3_batch

N = None


# -- agreement statistics ---------------------------------------------------------------
# Krippendorff (2011), "Computing Krippendorff's Alpha-Reliability", example C
KRIPP = [
    [1, 2, 3, 3, 2, 1, 4, 1, 2, N, N, N],
    [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, N, 3],
    [N, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, N],
    [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, N],
]
KRIPP_UNITS = [list(u) for u in zip(*KRIPP, strict=True)]


@pytest.mark.parametrize(
    ("level", "expected"), [("nominal", 0.743), ("ordinal", 0.815), ("interval", 0.849)]
)
def test_krippendorff_reference_values(level, expected):
    assert krippendorff_alpha(KRIPP_UNITS, level=level) == pytest.approx(expected, abs=5e-4)


def test_krippendorff_edge_cases():
    assert krippendorff_alpha([[1, 1], [2, 2], [3, 3]]) == pytest.approx(1.0)
    assert math.isnan(krippendorff_alpha([[1, 1], [1, 1]]))  # no variation: undefined
    assert math.isnan(krippendorff_alpha([[1, N], [N, 2]]))  # nothing pairable
    with pytest.raises(ValueError):
        krippendorff_alpha(KRIPP_UNITS, level="ratio")


def test_fleiss_reference_value():
    # Fleiss (1971) worked example as given on Wikipedia: 10 items, 14 raters
    table = [
        [0, 0, 0, 0, 14],
        [0, 2, 6, 4, 2],
        [0, 0, 3, 5, 6],
        [0, 3, 9, 2, 0],
        [2, 2, 8, 1, 1],
        [7, 7, 0, 0, 0],
        [3, 2, 6, 3, 0],
        [2, 5, 3, 2, 2],
        [6, 5, 2, 1, 0],
        [0, 2, 2, 3, 7],
    ]
    assert fleiss_kappa(table) == pytest.approx(0.210, abs=5e-4)
    assert math.isnan(fleiss_kappa([[3, 0], [3, 0]]))


def test_cohen_kappa_hand_computed():
    a = ["y", "y", "n", "n", "y", "n", "y", "y", "n", "y"]
    b = ["y", "n", "n", "n", "y", "n", "y", "y", "y", "y"]
    # p_o = 0.8, p_e = 0.6*0.6 + 0.4*0.4 = 0.52 -> (0.8 - 0.52) / 0.48
    assert cohen_kappa(a, b) == pytest.approx(0.28 / 0.48)
    assert cohen_kappa(a, a) == pytest.approx(1.0)
    assert cohen_kappa([*a, None], [*b, "y"]) == pytest.approx(0.28 / 0.48)  # missing skipped
    # weights only matter when disagreements differ in size
    x, y = [1, 2, 3, 4, 5], [1, 2, 3, 5, 4]
    assert cohen_kappa(x, y, weights="quadratic") > cohen_kappa(x, y)
    assert math.isnan(cohen_kappa(["y", "y"], ["y", "y"]))
    with pytest.raises(ValueError):
        cohen_kappa([1], [1, 2])


def test_counts_table_and_percent_agreement():
    ratings = [["a", "a", N], ["a", "b", "b"], [N, N, "a"]]
    table, cats = counts_table(ratings)
    assert cats == ["a", "b"] and table.tolist() == [[2, 0], [1, 2], [1, 0]]
    assert percent_agreement(ratings) == pytest.approx((1 + 1 / 3) / 2)


def test_bootstrap_ci_brackets_estimate():
    lo, hi = bootstrap_ci(
        lambda rows: krippendorff_alpha(rows, level="interval"), KRIPP_UNITS, n_boot=300
    )
    assert lo < krippendorff_alpha(KRIPP_UNITS, level="interval") < hi <= 1


# -- annotations ------------------------------------------------------------------------
def test_default_questions():
    en, es = default_questions("en"), default_questions("es", explanation=True)
    assert [q.id for q in en] == ["concept", "category", "relevance", "confidence"]
    assert es[-1].id == "explanation_match" and "¿" in es[0].prompt
    assert en[1].values == [v for v, _ in es[1].options]  # same keys in every language
    assert en[2].values == [1, 2, 3, 4, 5]
    with pytest.raises(ValueError):
        default_questions("fr")


def test_annotations_matrix_and_csv_roundtrip(tmp_path):
    ann = Annotations(
        [
            Annotation("ana", "F01", "category", "finding"),
            Annotation("ana", "F02", "category", "artifact"),
            Annotation("bea", "F01", "category", "finding"),
            Annotation("bea", "F01", "relevance", 4),
            Annotation("bea", "F01", DETECTED, ["d1", "d3"]),
        ]
    )
    items, raters, ratings = ann.matrix("category")
    assert items == ["F01", "F02"] and raters == ["ana", "bea"]
    assert ratings == [["finding", "finding"], ["artifact", None]]
    loaded = load_annotations(ann.save_csv(tmp_path / "a.csv"))
    assert loaded.records == ann.records  # ints and detection lists survive the CSV


# -- package ----------------------------------------------------------------------------
N_SAMPLES = 16


@pytest.fixture(scope="module")
def setup(tmp_path_factory, tiny_gemma3):
    root = tmp_path_factory.mktemp("val")
    images = root / "images"
    images.mkdir()
    batches = []
    for start in range(0, N_SAMPLES, 4):
        ids = list(range(start, start + 4))
        b = gemma3_batch([[5 + i % 7, 20 + i % 3, 40 + i] for i in ids], seed=start)
        b["meta"] = []
        for i in ids:
            Image.new("RGB", (64, 64), (i * 15, 80, 200 - i * 10)).save(images / f"{i}.png")
            b["meta"].append(
                {"image": f"images/{i}.png", "hospital": "</script><b>x</b>", "report": f"r{i}"}
            )
        batches.append(b)
    store = extract(tiny_gemma3, batches, root / "acts", ["llm.1"], dtype=torch.float32)
    torch.manual_seed(0)
    sae = SAE(SAEConfig(d_in=32, d_sae=48, k=6, metadata={"point": "llm.1"})).eval()
    with torch.no_grad():
        sae.b_enc.normal_(0, 0.5)
    scan = scan_features(store, sae)
    sample_freq = (scan.sample_max > 0).float().mean(0)
    features = [int(f) for f in torch.nonzero((sample_freq > 0.2) & (sample_freq < 0.8))[:4, 0]]
    assert len(features) == 4
    return root, store, sae, scan, features


def page_data(path):
    text = (path / "index.html").read_text(encoding="utf-8")
    payload = re.search(r'<script type="application/json" id="data">(.*?)</script>', text, re.S)
    return text, json.loads(payload.group(1))


def test_export_package(setup):
    root, store, sae, scan, features = setup
    explanations = {f: f"concept {f}" for f in features}
    pkg = export_package(
        store,
        sae,
        scan,
        features,
        root / "pkg",
        image_root=root,
        explanations=explanations,
        language="es",
        n_examples=3,
        n_detect=4,
        show_meta=["hospital"],
    )
    assert {p.name for p in (root / "pkg").iterdir()} == {
        "index.html",
        "key.json",
        "answers_template.csv",
    }
    assert sorted(pkg.features.values()) == sorted(features)
    assert pkg.codes == ["F01", "F02", "F03", "F04"]

    text, data = page_data(root / "pkg")
    assert data["package_id"] == pkg.package_id and data["ui"]["lang"] == "es"
    assert "</script><b>" not in text  # metadata cannot break out of the JSON block
    assert data["features"][0]["examples"][0]["meta"]["hospital"] == "</script><b>x</b>"
    # blinding: the page knows neither feature indices nor which detection items fire
    for f in data["features"]:
        assert set(f) == {"code", "explanation", "examples", "detect"}
        assert all(set(d) == {"id", "image", "text", "meta"} for d in f["detect"])
    assert [f["code"] for f in data["features"]] == pkg.codes

    for f in data["features"]:
        feature = pkg.features[f["code"]]
        assert f["explanation"] == f"concept {feature}"
        assert len(f["examples"]) == 3 and f["examples"][0]["image"].startswith("data:image/jpeg")
        truth = pkg.detection_truth(f["code"])
        assert [d["id"] for d in f["detect"]] == list(truth)
        top = scan.top_samples(feature, 5)[1].tolist()
        for item_id, active in truth.items():
            sample = pkg.key["detection"][f["code"]][item_id]["sample"]
            if active:  # held out: not among the examples shown with heatmaps
                assert sample in top[3:] and sample not in pkg.key["examples"][f["code"]]
            else:
                assert scan.sample_max[sample, feature] == 0

    with open(root / "pkg" / "answers_template.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4 * 5 and {r["question"] for r in rows} >= {"concept", "category"}

    loaded = ValidationPackage.load(root / "pkg")
    assert loaded.features == pkg.features and loaded.questions[1].options
    with pytest.raises(FileExistsError):
        export_package(store, sae, scan, features, root / "pkg")


def test_export_package_options(setup):
    root, store, sae, scan, features = setup
    pkg = export_package(
        store, sae, scan, features[:2], root / "plain", n_detect=0, text_key="report", seed=3
    )
    _, data = page_data(root / "plain")
    assert all(not f["detect"] and f["examples"][0]["image"] is None for f in data["features"])
    assert [q.id for q in pkg.questions] == ["concept", "category", "relevance", "confidence"]
    with pytest.raises(ValueError, match="explanations"):
        export_package(
            store,
            sae,
            scan,
            features,
            root / "bad",
            questions=default_questions(explanation=True),
        )
    with pytest.raises(ValueError, match="unique"):
        export_package(store, sae, scan, [features[0]] * 2, root / "bad2")


# -- evaluation -------------------------------------------------------------------------
def answers_file(path, pkg, annotator, category, relevance, detect):
    answers = {
        code: {"concept": f"thing {code}", "category": category(code), "relevance": relevance}
        for code in pkg.codes
    }
    detected = {code: detect(pkg.detection_truth(code)) for code in pkg.codes}
    path.write_text(
        json.dumps(
            {
                "package_id": pkg.package_id,
                "annotator": annotator,
                "answers": answers,
                "detected": detected,
            }
        )
    )


def test_evaluation_end_to_end(setup):
    root, store, sae, scan, features = setup
    pkg = export_package(store, sae, scan, features, root / "eval", n_examples=3, n_detect=4)
    out = root / "answers"
    out.mkdir()
    perfect = lambda truth: [i for i, a in truth.items() if a]  # noqa: E731
    everything = lambda truth: list(truth)  # noqa: E731
    cats = {"F01": "finding", "F02": "artifact", "F03": "anatomy", "F04": "finding"}
    answers_file(out / "a.json", pkg, "ana", cats.get, 4, perfect)
    answers_file(out / "b.json", pkg, "bea", cats.get, 5, perfect)
    flipped = {**cats, "F04": "artifact"}
    answers_file(out / "c.json", pkg, "cruz", flipped.get, 4, everything)
    (out / "key.json").write_text((root / "eval" / "key.json").read_text())  # skipped

    ann = load_annotations(out)
    assert ann.annotators == ["ana", "bea", "cruz"]

    scores = detection_scores(ann, pkg)
    by = {(r["annotator"], r["item"]): r["balanced_accuracy"] for r in scores}
    assert all(by[("ana", c)] == 1.0 for c in pkg.codes)
    assert all(by[("cruz", c)] == 0.5 for c in pkg.codes)  # ticking everything is chance

    cat = agreement(ann, "category", package=pkg, n_boot=200)
    assert cat["level"] == "nominal" and cat["n_items"] == 4 and cat["n_annotators"] == 3
    assert cat["pairwise_kappa"][("ana", "bea")] == pytest.approx(1.0)
    assert cat["pairwise_kappa"][("ana", "cruz")] < 1
    assert 0 < cat["krippendorff_alpha"] < 1 and len(cat["alpha_ci"]) == 2
    rel = agreement(ann, "relevance", package=pkg, n_boot=0)
    assert rel["level"] == "ordinal" and "alpha_ci" not in rel
    with pytest.raises(ValueError, match="free text"):
        agreement(ann, "concept", package=pkg)
    with pytest.raises(ValueError, match="two annotators"):
        agreement(ann.filter(annotators=["ana"]), "category", package=pkg)

    agreed = consensus(ann, "category")
    assert agreed == {"F01": "finding", "F02": "artifact", "F03": "anatomy", "F04": "finding"}
    assert consensus(ann, "relevance")["F01"] == 4.0

    ref = {pkg.features[c]: v for c, v in cats.items()}  # keyed by feature index
    vs = compare_to_reference(ann, ref, "category", package=pkg)
    assert vs["ana"] == pytest.approx(1.0) and vs["consensus"] == pytest.approx(1.0)
    assert vs["cruz"] < 1

    rows = feature_summary(
        ann, pkg, autointerp={pkg.features["F01"]: {"explanation": "x", "detection": {}}}
    )
    first = rows[0]
    assert first["code"] == "F01" and first["n_annotators"] == 3
    assert first["category"] == "finding" and first["category_share"] == 1.0
    assert first["relevance"] == 4.0 and first["relevance_mean"] == pytest.approx(13 / 3)
    assert first["human_detection"] == pytest.approx((1 + 1 + 0.5) / 3)
    assert first["explanation"] == "x" and first["llm_detection"] is None
    assert rows[3]["category_share"] == pytest.approx(2 / 3)
    assert first["concept"].count("|") == 2

    report = summarize(ann, pkg, n_boot=0)
    assert set(report["agreement"]) == {"category", "relevance", "confidence"}
    assert "error" in report["agreement"]["confidence"]  # nobody answered it
    assert report["human_detection"] == pytest.approx(np.mean([1, 1, 0.5]))


def test_custom_question_agreement():
    q = Question("severity", "Severity", "choice", (("low", "L"), ("mid", "M"), ("high", "H")))
    ann = Annotations(
        [Annotation(a, i, "severity", v) for a, i, v in [("x", "1", "low"), ("y", "1", "mid")]]
        + [Annotation(a, "2", "severity", "high") for a in "xy"]
    )
    nominal = agreement(ann, q, n_boot=0)
    ordinal = agreement(ann, q, level="ordinal", n_boot=0)
    assert nominal["level"] == "nominal" and ordinal["level"] == "ordinal"
    assert ordinal["krippendorff_alpha"] > nominal["krippendorff_alpha"]
