# sextante

Mechanistic interpretability for vision-language models, in pure PyTorch.

A sextant measures angles to tell you where you are. `sextante` measures a VLM's
internals (vision encoder, multimodal projector, language model) so you can see what it
represents and why it writes what it writes. It is built for medical VLMs (MedGemma,
LLaVA-Med) but works with any Hugging Face VLM once you describe it with a small adapter.

> Status: pre-alpha. All modules of the [plan](docs/plan.md) are in place (`adapters`,
> `activations`, `sae`, `features`, `validation`, `intervene`, `transfer`) and tested
> on tiny random models; full runs on MedGemma and real data come next.

[`notebooks/tour.ipynb`](notebooks/tour.ipynb) runs the whole pipeline on a small VLM
with a synthetic dataset on one GPU, and it is saved with its outputs, so you can
read it without running it.

## Install

```bash
uv add sextante        # once released; for now:
git clone https://github.com/JManuelHaces/sextante && cd sextante && uv sync
```

## Quick start

```python
import sextante
from transformers import AutoModelForImageTextToText

model = AutoModelForImageTextToText.from_pretrained("google/medgemma-4b-it", dtype="bfloat16")
model = model.to("cuda").eval()

mm = sextante.resolve(model)  # auto-detects the "gemma3" adapter
print(mm.point_names()[:3], "...")  # ['vision.0', 'vision.1', 'vision.2'] ...

# One forward, cache two points. Stops after llm.12, so later layers are not computed.
_, cache = sextante.run_with_cache(model, inputs, ["projector", "llm.12"])

# Batched extraction to disk, with per-sample metadata
store = sextante.extract(model, batches, "out/cxr", ["projector", "llm.12"], tokens="all")
rows = store.load("llm.12")  # rows.acts [N, d], rows.sample_idx, rows.position, ...
store.samples[rows.sample_idx[0]]  # {"id": ..., "report": ..., "lang": "es"}
```

Each batch is the processor output plus an optional `meta` list (one dict per sample).
See [`examples/extract_medgemma.py`](examples/extract_medgemma.py) for a full script.

### Hook points

| Name | What it is |
| --- | --- |
| `vision.{i}` | Output of vision-encoder layer `i` |
| `projector` | Output of the multimodal projector (image tokens in LLM space) |
| `llm.{i}` | Residual stream after decoder layer `i` (negative indices allowed) |
| `module:{path}` | Any submodule, by its `named_modules()` path |

### Editing activations

`sextante.hooks` registers functions that can return a replacement tensor. This is the
basis for ablation and steering:

```python
with sextante.hooks(model, {"llm.12": lambda act, point: act + 4.0 * direction}):
    out = model.generate(**inputs)
```

### Adding an architecture

```python
sextante.register_adapter(
    sextante.ModelAdapter(
        name="myvlm",
        model_types=("myvlm",),  # config.model_type
        vision_layers_paths=("model.vision.blocks",),
        projector_paths=("model.connector",),
        llm_layers_paths=("model.decoder.layers",),
    )
)
```

Built-in adapters: `gemma3` (Gemma 3, MedGemma) and `llava` (LLaVA in HF format,
including LLaVA-Med conversions).

## Sparse autoencoders

TopK (Gao et al., 2024), BatchTopK (Bussmann et al., 2024) and JumpReLU (Rajamanoharan
et al., 2024, as in GemmaScope), each optionally trained with the Matryoshka objective
(Bussmann et al., 2025), straight from a store:

```python
from sextante.sae import SAEConfig, TrainConfig, train_sae, evaluate, spliced_loss

result = train_sae(
    "out/cxr",
    "llm.12",
    SAEConfig(d_in=2560, d_sae=16384, activation="topk", k=64),
    TrainConfig(total_tokens=50_000_000, rows="all"),  # or rows="image" / "text"
    save_dir="out/sae-llm12",
)
sae = result.sae
latents = sae.encode(acts)  # [n, 16384], at most 64 non-zero per row

# Does the model still work with the layer replaced by the SAE reconstruction?
spliced_loss(model, sae, "llm.12", batches)  # ce_clean, ce_sae, ce_zero, loss_recovered
```

- Matryoshka: `SAEConfig(..., activation="batchtopk", matryoshka=(1024, 4096, 16384))`
  makes every prefix of the dictionary reconstruct on its own, so early latents carry
  general concepts. `evaluate` then also reports `explained_variance@<prefix>`.
- `SAE.from_gemma_scope(folder)` loads a Gemma Scope 2 SAE (e.g.
  `google/gemma-scope-2-4b-it`, `resid_post/layer_17_width_16k_l0_medium`), which reads
  `llm.17` of Gemma 3 4B and can be applied to MedGemma 4B.
- Inputs are normalised to mean norm `sqrt(d_in)`; the scale is stored in the SAE, so
  `encode` and `reconstruct` take raw activations.
- TopK uses the auxiliary loss to revive dead latents (no ReLU on the dead
  pre-activations, so latents that never fire still get gradient). JumpReLU uses
  straight-through estimators for its thresholds and an L0 penalty. `l0_coef` depends
  on the data and needs a sweep.
- Saved SAEs are `cfg.json` + `sae_weights.safetensors` with the tensor names used by
  SAELens and GemmaScope (`W_enc [d_in, d_sae]`, `W_dec [d_sae, d_in]`, `b_enc`,
  `b_dec`, `threshold`). `SAE.load_weights` reads those names. For GemmaScope, whose
  encoder does not subtract `b_dec`, use `load_weights(params, encoder_subtracts_b_dec=False)`.

See [`examples/train_sae.py`](examples/train_sae.py).

## Features

```python
from sextante.features import (
    scan_features,
    feature_table,
    sample_activations,
    patch_grid,
    token_activations,
    heatmap_overlay,
    tokens_html,
    interpret_feature,
    claude_llm,
)

scan = scan_features(store, sae)  # one pass: per-sample max, firing stats
values, samples = scan.top_samples(123, n=10)

sa = sample_activations(store, sae, "llm.12", int(samples[0]), 123)
heatmap_overlay(image, patch_grid(sa))  # activation over the image patches
tokens_html(token_activations(sa, tokenizer))  # report tokens shaded by activation

# Model property or corpus artifact? eta^2 / AUROC against sample metadata
table = feature_table(scan, store.samples, nuisance=["hospital", "view"], targets=["effusion"])
# each row: frequency, image_fraction, eta2:<key>, auroc:<key>, label in
# {"dead", "corpus-artifact", "domain", "dense", ""}

# LLM explanation + detection score (any Callable[[str], str]; Claude via the extra)
interpret_feature(store, sae, scan, 123, claude_llm(effort="low"), tokenizer=tokenizer)
```

`pip install 'sextante[claude]'` adds the Claude helper. See
[`examples/inspect_features.py`](examples/inspect_features.py), which writes a CSV of all
features and an HTML page of top examples with heatmaps.

The `label` column is a screen for what to inspect first, not a test: on a confounded
dataset (a finding concentrated in one hospital) nuisance and target associations mix.

## Clinical validation

Clinicians annotate features in a self-contained HTML page (no server, no internet).
Each feature shows its top examples with heatmaps and highlighted report tokens. After
it come a short questionnaire (free description, concept category, clinical relevance,
confidence, and whether the autointerp explanation matches) and a blinded detection
task: held-out activating samples are mixed with non-activating ones, all without
highlights.

```python
from sextante.validation import export_package, feature_summary, load_annotations, summarize

pkg = export_package(
    store,
    sae,
    scan,
    features,
    "out/pkg-01",
    tokenizer=tokenizer,
    image_root="data",
    language="es",
    explanations=explanations,
)
# send out/pkg-01/index.html; keep key.json (feature codes, detection answers) private

ann = load_annotations("out/answers-01")  # answers-*.json from the page, or a CSV

# Per question: Krippendorff's alpha with bootstrap CI, Fleiss' kappa, pairwise
# Cohen's kappa and % agreement; plus the mean human detection score.
summarize(ann, pkg)

# One row per feature: consensus answers, share agreeing, human vs. LLM detection.
feature_summary(ann, pkg)
```

- Features appear under shuffled codes (`F01`, ...), so neither the feature index nor
  any automatic label hints at the answer. The autointerp explanation is revealed only
  after the annotator has written their own description.
- Scale questions use ordinal alpha and quadratically weighted kappa; choice questions
  use nominal statistics. The agreement functions (`cohen_kappa`, `fleiss_kappa`,
  `krippendorff_alpha`, `bootstrap_ci`) also work on plain lists.
- Questions are configurable (`Question`); `default_questions("es")` gives the
  questionnaire in Spanish.

See [`examples/validation_package.py`](examples/validation_package.py) (`export` and
`evaluate` subcommands).

## Interventions

Steer, clamp or ablate SAE features while the model writes, then measure what changed
in the reports:

```python
from sextante.intervene import (
    AblateFeatures,
    Condition,
    SteerFeatures,
    generate,
    intervene,
    run_conditions,
)

# Swap a feature for another on the image tokens of layer 12
swap = AblateFeatures(sae, blue) + SteerFeatures(sae, red, alpha=8.0)
with intervene(model, {"llm.12": swap}, positions="image"):
    out = model.generate(**inputs, max_new_tokens=60)

# Same thing, returning only the new text (greedy, so conditions are comparable)
generate(model, inputs, {"llm.12": swap}, tokenizer=processor, positions="image")

# Several conditions over a dataset, scored against the reference reports
results = run_conditions(
    model,
    gen_batches,  # prompt-only processor outputs, meta=[{"report": ...}, ...]
    {
        "baseline": None,
        "no-marker": Condition({"llm.12": AblateFeatures(sae, [5007])}, positions="image"),
    },
    tokenizer=processor,
)
results["no-marker"]["hallucination_rate"], results["no-marker"]["omission_rate"]
```

- SAE edits are error-preserving: they change the activation by the decoder
  contribution of the edited latents only. The model keeps running on its own
  activations, not on the SAE reconstruction.
- `SteerFeatures` takes `alpha` in the feature's own activation units; its maximum
  over the corpus (`scan.sample_max[:, f].max()`) is a natural scale.
- `positions` selects the rows edited at LLM points: `all`, `image`, `text`, `prompt`
  (prefill only) or `generated` (decode steps only).
- Hallucination metrics compare the findings asserted in generated and reference
  reports. `KeywordFindings` is a small rule-based extractor (English and Spanish
  synonyms and negation cues, chest X-ray vocabulary by default). Any
  `Callable[[str], set[str]]` can replace it: a CheXbert or RadGraph labeller, or
  `llm_findings(claude_llm(), findings)`.

## Transfer

Compare features across languages, architectures and modalities:

```python
from sextante.transfer import (
    align_samples,
    decoder_similarity,
    linear_cka,
    match_features,
    mutual_matches,
    pair_samples,
    paired_feature_table,
    pooled_activations,
)

# EN vs. ES: the same image with its report in each language, one SAE
pairs = pair_samples(store.samples, key="image", group="lang", values=("en", "es"))
table = paired_feature_table(scan, pairs)  # label: shared / en-only / es-only / rare / ""

# MedGemma vs. LLaVA-Med: features matched by co-activation over the same samples
idx_a, idx_b = align_samples(store_a.samples, store_b.samples, key="id")
ab = match_features(scan_a, scan_b, idx_a, idx_b)
ba = match_features(scan_b, scan_a, idx_b, idx_a)
mutual_matches(ab, ba, min_similarity=0.5)  # [{"a": 12, "b": 803, "similarity": 0.81}, ...]
linear_cka(
    pooled_activations(store_a, "llm.17", rows="image", samples=idx_a),
    pooled_activations(store_b, "llm.16", rows="image", samples=idx_b),
)

# Two SAEs on the same point (one per modality, or two seeds): decoder cosines
decoder_similarity(sae_cxr, sae_fundus).mean_max()  # MMCS
```

Matching by activations needs no shared width or tokenizer, only shared samples:
each feature is summarised by its per-sample maximum (`FeatureScan.sample_max`).

## Store format

```
out/cxr/
  manifest.json          model, adapter, per-point width, row counts and shards
  samples.jsonl          one metadata object per sample
  acts/llm.12/shard_00000.safetensors   acts, sample_idx, position, is_image, token_id
```

Shards are memory-mapped on load. If a run is interrupted, `manifest.json` keeps
`"complete": false` and every shard written so far stays readable.

## Development

```bash
uv sync
uv run pytest          # tiny random VLMs, runs on CPU in seconds
uv run ruff check . && uv run ruff format .
```

## License

MIT
