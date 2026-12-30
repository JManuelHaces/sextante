"""Causal check of SAE finding latents: edit them while MedGemma writes the report.

If a latent stands for a finding (it detects pacemakers in the sparse probes, and lights
up on the device in the image), switching it off on the image tokens should make the
model stop mentioning the finding, and switching it on in a normal study should make the
model start mentioning it. Both are measured on PadChest-GR test studies (a different
hospital from the Open-I studies the SAEs were trained on):

* positives (studies with the finding, up to ``--n``): baseline report; the concept
  latent ablated on the image tokens (``ablate``) and on every token (``ablate_all``);
  the top-3 and top-16 probe latents of the label ablated (``ablate_top3``,
  ``ablate_top16`` on the image tokens, ``ablate_top16_all`` on every token); a control
  latent with a similar firing rate on image tokens ablated (``ablate_control``);
* normals (studies labelled normal, up to ``--n``): baseline; the concept latent clamped
  on every image token to its p99 activation on positive studies' patches (``steer_p99``)
  and to 2, 5, 10 and 20 times that (``steer_2x`` ... ``steer_20x``).

Edits are error-preserving (``sextante.intervene``: only the decoder contribution of the
edited latents changes). Decoding is greedy, so conditions differ only by the edit. The
score is the share of generated reports that assert the finding (keyword synonyms, not
negated), with a Wilson 95% interval, plus the paired flips against the baseline::

    python examples/intervene_reports.py --data-dir runs/padchest-gr/data \
        --probing runs/run2/padchest-gr-probing.json \
        --saes runs/openi/compare-llm.17/k64/topk runs/openi/compare-llm.17/k64/matryoshka \
        --n 40 --out runs/intervene/intervene-llm.17.json

``--limit`` (TEST) caps every study set. The JSON is rewritten after every concept.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

import sextante
from sextante import capture
from sextante.intervene import AblateFeatures, ClampFeatures, KeywordFindings, generate
from sextante.sae import SAE

sys.path.insert(0, str(Path(__file__).parent))
from cxr_images import load_for_model  # noqa: E402

PROMPT = "Describe the findings in this image."
REMOTE = "b2crypt:datasets/padchest-gr"
SYNONYMS = {
    "has_pacemaker": (
        "pacemaker",
        "pacemakers",
        "pacer",
        "pacing",
        "pacing lead",
        "pacing leads",
        "cardiac device",
        "cardiac rhythm device",
        "defibrillator",
        "icd",
        "pulse generator",
        "generator",
    ),
    "has_NSG_tube": (
        "nasogastric",
        "ng tube",
        "ngt",
        "feeding tube",
        "enteric tube",
        "gastric tube",
        "orogastric",
        "og tube",
        "dobhoff",
    ),
    "has_cardiomegaly": (
        "cardiomegaly",
        "enlarged heart",
        "heart is enlarged",
        "heart size is enlarged",
        "cardiac enlargement",
        "enlarged cardiac silhouette",
        "cardiac silhouette is enlarged",
        "enlargement of the cardiac silhouette",
        "enlarged cardiomediastinal silhouette",
        "cardiomediastinal silhouette is enlarged",
    ),
    "has_pleural_effusion": (
        "pleural effusion",
        "pleural effusions",
        "effusion",
        "effusions",
        "pleural fluid",
        "blunting of the costophrenic",
        "costophrenic angle blunting",
        "blunted costophrenic",
        "blunting of the right costophrenic",
        "blunting of the left costophrenic",
    ),
}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (mid - half, mid + half)


def eval_rows(data_dir: Path) -> list[dict]:
    """PadChest-GR test studies with has_* flags (gr_eval.jsonl from run2.sh if present)."""
    path = data_dir / "gr_eval.jsonl"
    if path.exists():
        with open(path) as fh:
            return [json.loads(line) for line in fh]
    full = data_dir / "padchest_gr.jsonl"
    if not full.exists():
        subprocess.run(
            ["rclone", "copy", REMOTE, str(data_dir), "--include", "padchest_gr.jsonl"],
            check=True,
        )
    rows = []
    with open(full) as fh:
        lines = fh.readlines()
    for line in lines:
        r = json.loads(line)
        if r["split"] != "test":
            continue
        out = {k: r[k] for k in ("id", "image", "labels", "normal", "source_min", "source_max")}
        out["report"] = r["report_en"]
        out |= {"has_" + lab.replace(" ", "_"): True for lab in r["labels"]}
        rows.append(out)
    return rows


def fetch(rows: list[dict], data_dir: Path) -> None:
    need = sorted({r["image"] for r in rows if not (data_dir / r["image"]).exists()})
    if need:
        lst = data_dir / "intervene-fetch.txt"
        lst.write_text("\n".join(need) + "\n")
        subprocess.run(
            ["rclone", "copy", REMOTE, str(data_dir), "--files-from", str(lst)]
            + ["--transfers", "16", "--checkers", "16"],
            check=True,
        )


def make_batches(rows: list[dict], processor, data_dir: Path, batch_size: int) -> list[dict]:
    out = []
    for i in range(0, len(rows), batch_size):
        chunk = rows[i : i + batch_size]
        conv = []
        for s in chunk:
            window = (s["source_min"], s["source_max"]) if "source_min" in s else None
            image = load_for_model(
                data_dir / s["image"], window=window, invert=bool(s.get("invert"))
            )
            conv.append(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": image},
                            {"type": "text", "text": PROMPT},
                        ],
                    }
                ]
            )
        inputs = processor.apply_chat_template(
            conv,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"padding": True},
        )
        out.append(dict(inputs))
    return out


@torch.no_grad()
def image_latents(model_map, batches: list[dict], point: str, sae: SAE) -> torch.Tensor:
    """SAE latents [n_patches, d_sae] of every image token of ``batches`` (prompt pass)."""
    device = next(model_map.model.parameters()).device
    out = []
    for b in batches:
        inputs = {k: v.to(device) for k, v in b.items() if isinstance(v, torch.Tensor)}
        with capture(model_map, [point]) as cache:
            model_map.model(**inputs)
        is_img = inputs["input_ids"] == model_map.image_token_id
        out.append(sae.encode(cache[point][is_img]).float().cpu())
    return torch.cat(out)


def run_gen(model_map, batches, edits, processor, positions, max_new) -> list[str]:
    texts: list[str] = []
    for b in batches:
        texts += generate(
            model_map,
            b,
            edits,
            tokenizer=processor,
            positions=positions,
            max_new_tokens=max_new,
        )
    return texts


def score(texts: list[str], label: str, extractor: KeywordFindings) -> dict:
    hits = [label in extractor(t) for t in texts]
    k, n = sum(hits), len(hits)
    return {
        "n": n,
        "mentions": k,
        "rate": k / n if n else math.nan,
        "ci95": wilson(k, n),
        "hits": hits,
    }


def compare(base: dict, edited: dict, rows, base_texts, texts, n_examples: int) -> dict:
    pairs = list(enumerate(zip(base["hits"], edited["hits"], strict=True)))
    lost = [i for i, (a, b) in pairs if a and not b]
    gained = [i for i, (a, b) in pairs if b and not a]
    examples = [
        {"id": rows[i]["id"], "baseline": base_texts[i], "edited": texts[i]}
        for i in (lost or gained)[:n_examples]
    ]
    return {"lost": len(lost), "gained": len(gained), "examples": examples}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--probing", type=Path, required=True, help="padchest-gr probing.json")
    parser.add_argument("--saes", nargs="+", required=True, help="SAE folders (<k64>/<arch>)")
    parser.add_argument("--labels", nargs="+", default=list(SYNONYMS))
    parser.add_argument("--point", default="llm.17")
    parser.add_argument("--model", default="google/medgemma-4b-it")
    parser.add_argument("--n", type=int, default=40)
    parser.add_argument("--limit", type=int, default=None, help="TEST: cap every study set")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--examples", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("runs/intervene/intervene-llm.17.json"))
    args = parser.parse_args()

    sextante.seed_everything(args.seed)
    sextante.get_logger()
    t0 = time.time()
    n = min(args.n, args.limit or args.n)
    rng = random.Random(args.seed)
    rows = eval_rows(args.data_dir)
    normals = [r for r in rows if r.get("normal")]
    rng.shuffle(normals)
    normals = normals[:n]
    positives = {}
    for label in args.labels:
        pos = [r for r in rows if r.get(label)]
        rng.shuffle(pos)
        positives[label] = pos[:n]
    fetch(normals + [r for p in positives.values() for r in p], args.data_dir)
    print(f"{len(normals)} normals, positives { ({k: len(v) for k, v in positives.items()}) }")

    processor = AutoProcessor.from_pretrained(args.model)
    processor.tokenizer.padding_side = "left"  # generation needs left padding
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16)
    model_map = sextante.resolve(model.to("cuda" if torch.cuda.is_available() else "cpu").eval())
    device = next(model.parameters()).device
    probing = json.loads(args.probing.read_text())
    saes = {f"{Path(f).parent.name}:{Path(f).name}": Path(f) for f in args.saes}
    synonyms = {
        lab: SYNONYMS.get(lab, (lab.removeprefix("has_").replace("_", " "),)) for lab in args.labels
    }
    extractor = KeywordFindings(synonyms)
    gen = {"positions": "image", "max_new": args.max_new_tokens}

    def log(msg: str) -> None:
        print(f"[{(time.time() - t0) / 60:5.1f} min] {msg}", flush=True)

    normal_batches = make_batches(normals, processor, args.data_dir, args.batch_size)
    normal_base = run_gen(model_map, normal_batches, {}, processor, **gen)
    log(f"normal baseline: {len(normal_base)} reports")
    result = {
        "point": args.point,
        "model": args.model,
        "prompt": PROMPT,
        "n": n,
        "synonyms": {k: list(v) for k, v in synonyms.items()},
        "normals": {"ids": [r["id"] for r in normals], "baseline_texts": normal_base},
        "concepts": {},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for label in args.labels:
        rows_pos = positives[label]
        if not rows_pos:
            log(f"{label}: no positive studies, skipped")
            continue
        pos_batches = make_batches(rows_pos, processor, args.data_dir, args.batch_size)
        pos_base = run_gen(model_map, pos_batches, {}, processor, **gen)
        base_pos = score(pos_base, label, extractor)
        base_norm = score(normal_base, label, extractor)
        ref = score([r["report"] for r in rows_pos], label, extractor)
        log(
            f"{label}: baseline mentions {base_pos['rate']:.2f} on positives "
            f"(reference {ref['rate']:.2f}), "
            f"{base_norm['rate']:.2f} on normals"
        )
        entry = {
            "ids": [r["id"] for r in rows_pos],
            "reference": ref,
            "baseline_positive": base_pos | {"texts": pos_base},
            "baseline_normal": base_norm,
            "saes": {},
        }
        for name, folder in saes.items():
            probe = probing["saes"].get(name, {}).get("image", {}).get(label)
            if probe is None:
                log(f"{label} {name}: not in {args.probing}, skipped")
                continue
            sae = SAE.load(folder, device=device)
            latent, top3 = probe["latents"][0], probe["latents"][:3]
            top16 = probe["latents"][:16]
            pos_lat = image_latents(model_map, pos_batches, args.point, sae)
            norm_lat = image_latents(model_map, normal_batches, args.point, sae)
            freq = torch.cat([pos_lat, norm_lat]).gt(0).float().mean(0)
            p99 = float(torch.quantile(pos_lat[:, latent], 0.99))
            # control: a latent with a similar image-token firing rate, outside the top 3
            diff = (freq.clamp_min(1e-6).log() - freq[latent].clamp_min(1e-6).log()).abs()
            diff[top3] = math.inf
            close = diff.argsort()[:20].tolist()
            control = random.Random(f"{args.seed}-{label}-{name}").choice(close)
            info = {
                "latent": latent,
                "top3": top3,
                "top16": top16,
                "control": control,
                "freq_image": float(freq[latent]),
                "freq_control": float(freq[control]),
                "p99_positive": p99,
                "mean_on_positive": float(pos_lat[:, latent].mean()),
                "mean_on_normal": float(norm_lat[:, latent].mean()),
                "auroc_k1": probe["scores"]["1"]["auroc"],
                "conditions": {},
            }
            p = args.point
            pos_conditions = {
                "ablate": ({p: AblateFeatures(sae, latent)}, "image"),
                "ablate_all": ({p: AblateFeatures(sae, latent)}, "all"),
                "ablate_top3": ({p: AblateFeatures(sae, top3)}, "image"),
                "ablate_top16": ({p: AblateFeatures(sae, top16)}, "image"),
                "ablate_top16_all": ({p: AblateFeatures(sae, top16)}, "all"),
                "ablate_control": ({p: AblateFeatures(sae, control)}, "image"),
            }
            for cname, (edits, positions) in pos_conditions.items():
                texts = run_gen(
                    model_map, pos_batches, edits, processor, positions, args.max_new_tokens
                )
                s = score(texts, label, extractor)
                info["conditions"][cname] = (
                    s
                    | {"set": "positive", "texts": texts}
                    | compare(base_pos, s, rows_pos, pos_base, texts, args.examples)
                )
                log(f"{label} {name} {cname}: {base_pos['rate']:.2f} -> {s['rate']:.2f}")
            steer = [("steer_p99", p99)] + [(f"steer_{m}x", m * p99) for m in (2, 5, 10, 20)]
            for cname, value in steer:
                edits = {p: ClampFeatures(sae, {latent: value})}
                texts = run_gen(
                    model_map, normal_batches, edits, processor, "image", args.max_new_tokens
                )
                s = score(texts, label, extractor)
                info["conditions"][cname] = (
                    s
                    | {"set": "normal", "value": value, "texts": texts}
                    | compare(base_norm, s, normals, normal_base, texts, args.examples)
                )
                log(
                    f"{label} {name} {cname} (={value:.1f}): "
                    f"{base_norm['rate']:.2f} -> {s['rate']:.2f}"
                )
            entry["saes"][name] = info
            del sae, pos_lat, norm_lat
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            result["concepts"][label] = entry
            args.out.write_text(json.dumps(result, indent=1))
        result["concepts"][label] = entry
        args.out.write_text(json.dumps(result, indent=1))
    log(f"wrote {args.out}")


if __name__ == "__main__":
    main()
