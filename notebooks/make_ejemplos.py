"""Generate notebooks/ejemplos_visuales.ipynb (python notebooks/make_ejemplos.py). Needs a GPU box."""

import json
from pathlib import Path

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append(
        {
            "cell_type": "code",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": s.strip("\n"),
        }
    )


md(r"""
# Ejemplos visuales: ¿dónde mira el latente de cada SAE?

Radiografías de **PadChest-GR** (estudios de evaluación, otro hospital que el de entrenamiento) con un
hallazgo cuya ubicación marcó un radiólogo (caja blanca). Para cada SAE tomamos **su latente de ese hallazgo**
(el que mejor lo detecta solo, k = 1, en las sondas dispersas) y pintamos cuánto se activa en cada uno de los
256 parches de imagen de MedGemma (rejilla de 16 × 16 sobre la imagen de 896 × 896 que ve el modelo).

* Capa 17 de MedGemma 4B; SAEs de la corrida 1 a L0 ≈ 64 (JumpReLU: L0 26) y Gemma Scope 2 *medium*.
* Colores en la misma escala por columna (por SAE): el máximo es el percentil 99.9 de ese latente en todos los
  parches de imagen de evaluación. Gris = el latente no se activa.
* El título de cada panel: número de latente, AUROC de ese latente solo (k = 1) para el hallazgo, y su
  activación máxima en el estudio.

Nada aquí es entrenado para localizar: las SAEs nunca vieron cajas ni etiquetas. Si el latente se enciende en
la caja, el modelo representa el hallazgo *en el lugar donde está*.
""")

code(r"""
import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle
from PIL import Image

import sextante
from sextante.sae import SAE

sys.path.insert(0, "../examples")
from cxr_images import load_for_model  # noqa: E402

ROOT = Path("..")
GR = ROOT / "runs/run2/padchest-gr"
DATA = GR / "data"
SAE_DIRS = {
    "TopK": ROOT / "runs/openi/compare-llm.17/k64/topk",
    "BatchTopK": ROOT / "runs/openi/compare-llm.17/k64/batchtopk",
    "Matryoshka": ROOT / "runs/openi/compare-llm.17/k64/matryoshka",
    "JumpReLU": ROOT / "runs/openi/compare-llm.17/j64/jumprelu",
    "Gemma Scope 2": ROOT / "runs/gemma-scope-2/resid_post/layer_17_width_16k_l0_medium",
}
PROBE_NAME = {
    "TopK": "k64:topk", "BatchTopK": "k64:batchtopk", "Matryoshka": "k64:matryoshka",
    "JumpReLU": "j64:jumprelu", "Gemma Scope 2": "gemma-scope:layer_17_width_16k_l0_medium",
}
device = "cuda" if torch.cuda.is_available() else "cpu"
plt.rcParams.update({"figure.dpi": 100})
print(device)
""")

code(r"""
# Activaciones de evaluación (capa 17): 256 parches de imagen por estudio, en orden de la rejilla
store = sextante.ActivationStore(GR / "acts-eval")
rows = store.load("llm.17")
img = rows.is_image
acts, smp, pos = rows.acts[img], rows.sample_idx[img], rows.position[img]
order = torch.argsort(smp * 100_000 + pos)
acts, smp = acts[order], smp[order]
n = int(smp.max()) + 1
assert len(acts) == n * 256, "se esperaban 256 parches por estudio"
X = acts.reshape(n, 256, -1)  # [estudios, parches, 2560]
meta = store.samples
full = {json.loads(l)["id"]: json.loads(l) for l in open(DATA / "padchest_gr.jsonl")}
probing = json.load(open(ROOT / "runs/run2/padchest-gr-probing.json"))
print(X.shape, len(meta), "estudios de evaluación")

saes = {k: (SAE.from_gemma_scope(d, device=device) if "Gemma" in k else SAE.load(d, device=device))
        for k, d in SAE_DIRS.items()}
""")

code(r"""
@torch.no_grad()
def latent_maps(sae, j, chunk=64):
    # [estudios, 256]: activación del latente j en cada parche
    out = []
    for i in range(0, n, chunk):
        a = sae.encode(X[i:i + chunk].reshape(-1, X.shape[-1]).to(device).float())
        out.append(a[:, j].reshape(-1, 256).cpu())
    return torch.cat(out)


def latent_for(label, name):
    r = probing["saes"][PROBE_NAME[name]]["image"][label]
    return r["latents"][0], r["scores"]["1"]["auroc"]


def boxes_for(sample, label_text):
    f = full.get(sample["id"], {})
    return [b for fi in f.get("findings", []) if label_text in (fi.get("labels") or []) for b in (fi.get("boxes") or [])]


def fetch(samples):
    need = [s["image"] for s in samples if not (DATA / s["image"]).exists()]
    if need:
        lst = DATA / "fetch.txt"
        lst.write_text("\n".join(need) + "\n")
        subprocess.run(["rclone", "copy", "b2crypt:datasets/padchest-gr", str(DATA),
                        "--files-from", str(lst), "--transfers", "16"], check=True)


def picture(s):
    window = (s["source_min"], s["source_max"]) if "source_min" in s else None
    im = load_for_model(DATA / s["image"], window=window).convert("L")
    return np.asarray(im.resize((896, 896)))  # el procesador de MedGemma lleva la imagen a 896 x 896


def show(label, n_pos=2, n_neg=1, seed=0):
    text = label.removeprefix("has_").replace("_", " ")
    y = torch.tensor([bool(m.get(label)) for m in meta])
    maps, info = {}, {}
    for name, sae in saes.items():
        j, auc = latent_for(label, name)
        maps[name] = latent_maps(sae, j)
        info[name] = (j, auc, float(torch.quantile(maps[name][maps[name] > 0].float(), 0.999))
                      if (maps[name] > 0).any() else 1.0)
    # ejemplos: positivos con caja del radiólogo, elegidos por la activación media de todas las SAEs
    score = sum(maps[k].amax(1) / info[k][2] for k in saes) / len(saes)
    pos_idx = [int(i) for i in torch.argsort(-score) if y[i] and boxes_for(meta[int(i)], text)][:n_pos]
    g = torch.Generator().manual_seed(seed)
    neg_pool = [i for i in range(n) if meta[i].get("normal")]
    neg_idx = [neg_pool[int(k)] for k in torch.randperm(len(neg_pool), generator=g)[:n_neg]]
    chosen = pos_idx + neg_idx
    fetch([meta[i] for i in chosen])

    cols = 1 + len(saes)
    fig, axes = plt.subplots(len(chosen), cols, figsize=(3.1 * cols, 3.3 * len(chosen)))
    for r, i in enumerate(chosen):
        s, pic = meta[i], picture(meta[i])
        ax = axes[r, 0]
        ax.imshow(pic, cmap="gray")
        for b in boxes_for(s, text):
            x0, y0, x1, y1 = (np.array(b) * 896).tolist()
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="white", lw=2))
        tag = "CON " + text if y[i] else "estudio normal"
        ax.set_title(f"{tag}\n{', '.join(s['labels'][:3]) or 'normal'}", fontsize=8)
        for c, name in enumerate(saes, start=1):
            j, auc, vmax = info[name]
            m = maps[name][i].reshape(16, 16).float().numpy()
            ax = axes[r, c]
            ax.imshow(pic, cmap="gray")
            ax.imshow(np.ma.masked_where(m <= 0, m), cmap="inferno", alpha=0.6, vmin=0, vmax=vmax,
                      extent=(0, 896, 896, 0), interpolation="nearest")
            for b in boxes_for(s, text):
                x0, y0, x1, y1 = (np.array(b) * 896).tolist()
                ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="cyan", lw=1.2))
            ax.set_title(f"{name}  #{j}\nAUROC {auc:.2f}  máx {m.max():.1f}", fontsize=8)
        for ax in axes[r]:
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"Latente de «{text}» en cada SAE (caja = radiólogo)", fontsize=12)
    plt.tight_layout(); plt.show()
    return maps, info
""")

md(r"""
## Marcapasos

Un objeto con forma y lugar muy definidos. Con un solo latente todas las SAEs propias lo detectan casi
perfecto (AUROC ≈ 0.99).
""")
code('_ = show("has_pacemaker")')

md(r"""
## Sonda nasogástrica
""")
code('_ = show("has_NSG_tube")')

md(r"""
## Cardiomegalia

Un hallazgo de tamaño, no de un objeto: no hay un punto donde "esté". Aquí importa si el latente se enciende
sobre la silueta cardiaca.
""")
code('maps_cardio, info_cardio = show("has_cardiomegaly")')

md(r"""
## Derrame pleural

Con un solo latente, TopK, BatchTopK y JumpReLU llegan a AUROC 0.95 a 0.98 y su latente se enciende en las
bases pulmonares, donde está el derrame. Matryoshka no: su mejor latente (#848) llega a 0.75 y es el mismo que
usa para la sonda nasogástrica, un latente general de "paciente con dispositivos o grave" que se enciende en el
mediastino. Matryoshka llega a 0.98 con 16 latentes: el derrame específico está más adentro de su diccionario.
""")
code('_ = show("has_pleural_effusion")')

md(r"""
## ¿Qué estudios activan más a cada latente?

Los 6 estudios de evaluación con mayor activación del latente de cardiomegalia de cada SAE. ✓ = el radiólogo
etiquetó cardiomegalia. Un buen latente debería tener casi todos sus estudios más activos con el hallazgo.
""")
code(r"""
label, text = "has_cardiomegaly", "cardiomegaly"
y = torch.tensor([bool(m.get(label)) for m in meta])
top = {name: torch.argsort(-maps_cardio[name].amax(1))[:6].tolist() for name in saes}
fetch([meta[i] for v in top.values() for i in v])
fig, axes = plt.subplots(len(saes), 6, figsize=(15, 2.7 * len(saes)))
for r, name in enumerate(saes):
    hits = sum(bool(y[i]) for i in top[name])
    for c, i in enumerate(top[name]):
        ax = axes[r, c]
        ax.imshow(picture(meta[i]), cmap="gray")
        m = maps_cardio[name][i].reshape(16, 16).float().numpy()
        ax.imshow(np.ma.masked_where(m <= 0, m), cmap="inferno", alpha=0.5, extent=(0, 896, 896, 0),
                  interpolation="nearest")
        ax.set_title(("✓ " if y[i] else "✗ ") + ", ".join(meta[i]["labels"][:2]), fontsize=7)
        ax.set_xticks([]); ax.set_yticks([])
    axes[r, 0].set_ylabel(f"{name}\n{hits}/6 con cardiomegalia", fontsize=9)
plt.tight_layout(); plt.show()
""")

md(r"""
## Cómo leerlo

* **Objetos (marcapasos, sonda):** el latente se enciende justo sobre el objeto, dentro de la caja del radiólogo,
  y no en el estudio normal. Esto es lo más fácil de mostrar: la SAE encontró sola un "detector de marcapasos"
  en MedGemma, sin etiquetas.
* **Cardiomegalia y derrame:** la activación sigue a la anatomía (silueta cardiaca, bases pulmonares), más
  difusa porque el hallazgo es de tamaño o de borde, no un objeto.
* **Sonda nasogástrica:** el latente sigue el trayecto del tubo por el esófago (la caja solo marca la punta en el
  estómago).
* **Entre arquitecturas:** TopK, BatchTopK y JumpReLU encuentran latentes muy parecidos y específicos. Los mejores
  latentes de Matryoshka tienen números bajos (#848, #886, #903): están en los primeros grupos del diccionario,
  que por diseño guardan conceptos **generales**. Por eso su latente de derrame es en realidad uno de "paciente
  con dispositivos" y se activa un poco en el estudio normal. Es la otra cara de su menor absorción.
* **Gemma Scope**, entrenada en texto general, tiene latentes más ruidosos en imagen (activación fuera de la
  caja y en estudios normales) y en cardiomegalia solo 2 de sus 6 estudios más activos la tienen (TopK 6/6).
* Es un ejemplo cualitativo: las cifras de la comparación están en `resultados_runs_1_2.ipynb`.
""")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "sextante (.venv)", "language": "python", "name": "sextante"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
out = Path(__file__).with_name("ejemplos_visuales.ipynb")
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print(f"wrote {out}")
