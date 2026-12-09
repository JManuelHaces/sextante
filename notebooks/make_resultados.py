"""Generate notebooks/resultados_runs_1_2.ipynb (python notebooks/make_resultados.py)."""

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
# Arquitecturas de SAE en MedGemma 4B: resultados de las corridas 1 y 2

**Pregunta.** ¿Qué arquitectura de *sparse autoencoder* (SAE) da latentes más útiles para interpretar un
modelo de visión y lenguaje médico? Comparamos **TopK**, **BatchTopK**, **Matryoshka** (BatchTopK entrenada
para que cada prefijo del diccionario reconstruya por sí solo) y **JumpReLU**, todas de 16 384 latentes,
entrenadas con las mismas activaciones y el mismo número de tokens (10 M). Las SAEs públicas de
**Gemma Scope 2** (Google, entrenadas sobre texto general en Gemma 3 4B-it, de la que MedGemma deriva) son la
referencia externa.

**Modelo.** MedGemma 4B-it, *residual stream* de las capas 9, 17, 22 y 29 (las mismas de Gemma Scope 2).
Cada estudio entra como chat: la radiografía con la instrucción "Describe the findings in this image." y
el reporte real como respuesta (*teacher forcing*), así que hay activaciones para los 256 tokens de imagen
y para cada token del reporte. El token BOS (norma 9 a 14 veces la mediana) queda fuera de todo.

**Datos.**

| Dataset | Uso | Estudios |
| --- | --- | --- |
| IU X-Ray (Open-I) | Entrenar las SAEs, reconstrucción, sondas con etiquetas MeSH, absorción | 3 826 (evaluación separada por paciente) |
| PadChest-GR | Sondas con 43 hallazgos etiquetados por radiólogos, otro hospital | 4 555 |

**Corridas.** La corrida 1 (capa 17, tres niveles de L0) se hizo en una A40 en 3 h. La corrida 2 (capas 9, 22
y 29 a L0 ≈ 64, absorción por token y PadChest-GR) se hizo en 2 A100 en ~1.5 h, el 9 de diciembre de 2026.
Código: `examples/run_openi_medgemma.sh`, `examples/run2.sh`, `examples/analyze_saes.py`,
`examples/token_absorption.py`. Este notebook solo lee los JSON de resultados: corre en la Mac.
""")

md(r"""
## Cómo se mide cada cosa

| Métrica | Qué mide | Mejor si |
| --- | --- | --- |
| **L0** | Latentes activos por token: qué tan dispersa es la explicación | Se compara a L0 igual |
| **EV** (varianza explicada) | Fracción del residual que la SAE reconstruye; aparte en tokens de imagen y de texto | Alta |
| **Latentes muertos** | Latentes que nunca se activan en los estudios de evaluación: diccionario desperdiciado | Pocos |
| **CE recuperada** | Se sustituye el residual por la reconstrucción dentro del modelo y se mide cuánto de la pérdida del reporte se conserva (1 = igual al original, 0 = como borrar la capa) | Cerca de 1 |
| **Sonda dispersa k** | Regresión logística con solo los k latentes más asociados a un hallazgo, con validación cruzada de 5 particiones; se compara con una sonda sobre todo el residual ("techo denso") | AUROC alto con k pequeño |
| **Absorción** | Casos donde el modelo sí codifica el concepto, el latente principal del concepto se calla y otro latente alineado con la dirección del concepto carga ≥40 % de la señal | Baja |
""")

code(r"""
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown, display

RUN1 = Path(os.environ.get("RUN1", "../runs/openi"))
RUN2 = Path(os.environ.get("RUN2", "../runs/run2"))
# Si faltan, se bajan del bucket cifrado:
#   rclone copy b2crypt:runs/run1-openi-medgemma ../runs/openi --exclude "acts-*/**" --exclude "analysis/*/scan-*/**"
#   rclone copy b2crypt:runs/run2 ../runs/run2 --exclude "acts-*/**" --exclude "analysis/*/scan-*/**"

ARCH = {"topk": "TopK", "batchtopk": "BatchTopK", "matryoshka": "Matryoshka", "jumprelu": "JumpReLU"}
COLOR = {"TopK": "#4C72B0", "BatchTopK": "#DD8452", "Matryoshka": "#55A868", "JumpReLU": "#C44E52",
         "Gemma Scope 2": "#8172B3"}
MARK = {"TopK": "o", "BatchTopK": "s", "Matryoshka": "D", "JumpReLU": "^", "Gemma Scope 2": "x"}
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3})


def load(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    display(Markdown("\n".join(out)))


def arch_of(name):
    if name.startswith("gemma-scope"):
        return "Gemma Scope 2"
    return ARCH[name.split(":")[-1]]


def compare_results(layer_dir):
    # {(arch, nombre): metrics} de todos los results.json de una capa
    out = {}
    for res in sorted(Path(layer_dir).glob("*/results.json")):
        for name, v in json.loads(res.read_text()).items():
            key = name if name.startswith("gemma-scope") else f"{res.parent.name}:{name}"
            r = v["reconstruction"]
            out[key] = {
                "arch": arch_of(name),
                "l0": r["all"]["l0"],
                "ev": r["all"]["explained_variance"],
                "ev_img": r["image"]["explained_variance"],
                "ev_txt": r["text"]["explained_variance"],
                "dead": r["all"]["dead_fraction"],
                "ce": v.get("spliced", {}).get("loss_recovered", float("nan")),
            }
    return out


L17 = compare_results(RUN1 / "compare-llm.17")
LAYERS = {17: L17}
for L in (9, 22, 29):
    d = RUN2 / f"openi-llm.{L}" / f"compare-llm.{L}"
    if d.exists():
        LAYERS[L] = compare_results(d)
print("capas con resultados:", sorted(LAYERS), "| SAEs en la capa 17:", len(L17))
""")

md(r"""
## 1. Reconstrucción en la capa 17 (corrida 1)

Cada punto es una SAE. A la izquierda y arriba es mejor: más varianza explicada con menos latentes activos.
""")

code(r"""
fig, axes = plt.subplots(1, 4, figsize=(17, 3.8))
for ax, (key, title) in zip(axes, [("ev", "EV, todos los tokens"), ("ev_img", "EV, tokens de imagen"),
                                   ("ev_txt", "EV, tokens de texto"), ("dead", "Latentes muertos (eval)")]):
    for arch in COLOR:
        pts = sorted((m["l0"], m[key]) for m in L17.values() if m["arch"] == arch)
        if pts:
            x, y = zip(*pts)
            ax.plot(x, y, marker=MARK[arch], color=COLOR[arch], label=arch, lw=1.5)
    ax.set_xscale("log"); ax.set_xlabel("L0 (latentes activos por token)"); ax.set_title(title)
axes[0].legend(fontsize=8)
plt.tight_layout(); plt.show()

rows = [(k, m["arch"], f"{m['l0']:.1f}", f"{m['ev']:.3f}", f"{m['ev_img']:.3f}", f"{m['ev_txt']:.3f}",
         f"{m['dead']:.0%}", f"{m['ce']:.4f}") for k, m in sorted(L17.items(), key=lambda kv: (kv[1]['arch'], kv[1]['l0']))]
table(["SAE", "Arquitectura", "L0", "EV", "EV imagen", "EV texto", "Muertos", "CE recuperada"], rows)
""")

md(r"""
**Lectura.** TopK, BatchTopK, Matryoshka y JumpReLU caen sobre la misma frontera: a L0 igual reconstruyen
lo mismo (diferencias de 0.003 en EV) y conservan prácticamente toda la pérdida del modelo (CE recuperada
0.993 a 0.999). Donde se separan es en el **diccionario**: Matryoshka deja la mitad o menos de latentes muertos
que TopK. Gemma Scope 2 reconstruye mucho peor, sobre todo los tokens de imagen: una SAE entrenada con texto
general no cubre la imagen médica. La JumpReLU quedó más dispersa que su objetivo (L0 14, 26 y 51 en vez de
32, 64 y 128), pero sobre la misma frontera.
""")

md(r"""
## 2. ¿Se sostiene en otras capas? (corrida 2, L0 ≈ 64)

Mismo entrenamiento en las capas 9, 22 y 29. La capa 17 viene de la corrida 1 (TopK, BatchTopK y Matryoshka
a L0 64 y la JumpReLU con objetivo 64).
""")

code(r"""
def at64(layer):
    res = LAYERS[layer]
    pick = {}
    for k, m in res.items():
        if k.startswith("k64:") or k.startswith("j64:"):
            pick[m["arch"]] = m
        elif "l0_medium" in k:
            pick["Gemma Scope 2"] = m
    return pick

layers = sorted(LAYERS)
archs = list(COLOR)
fig, axes = plt.subplots(1, 3, figsize=(16, 3.8))
for ax, (key, title) in zip(axes, [("ev_img", "EV en tokens de imagen"), ("ev_txt", "EV en tokens de texto"),
                                   ("dead", "Latentes muertos (eval)")]):
    w = 0.16
    for i, arch in enumerate(archs):
        vals = [at64(L).get(arch, {}).get(key, np.nan) for L in layers]
        ax.bar(np.arange(len(layers)) + (i - 2) * w, vals, w, color=COLOR[arch], label=arch)
    ax.set_xticks(range(len(layers)), [f"capa {L}" for L in layers]); ax.set_title(title)
    if key != "dead":
        ax.set_ylim(0.5, 1.0)
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, fontsize=9, bbox_to_anchor=(0.5, -0.06))
plt.tight_layout(); plt.show()

rows = []
for L in layers:
    for arch, m in at64(L).items():
        rows.append((L, arch, f"{m['l0']:.1f}", f"{m['ev']:.3f}", f"{m['ev_img']:.3f}", f"{m['ev_txt']:.3f}",
                     f"{m['dead']:.0%}", f"{m['ce']:.4f}"))
table(["Capa", "Arquitectura", "L0", "EV", "EV imagen", "EV texto", "Muertos", "CE recuperada"], rows)
""")

md(r"""
**Lectura.** El patrón de la capa 17 se repite: las cuatro arquitecturas propias reconstruyen igual en cada
capa, y Gemma Scope 2 (aquí la versión *medium*, L0 ≈ 70) queda muy por debajo, con la brecha más grande en
los tokens de imagen. Las capas profundas son más difíciles de reconstruir para todas.
""")

md(r"""
## 3. Sondas dispersas: ¿cuántos latentes hacen falta para leer un hallazgo?

Para cada hallazgo se toman los k latentes con mayor diferencia de activación entre estudios con y sin el
hallazgo (máximo por estudio sobre los **tokens de imagen**, antes de cualquier palabra del reporte) y se
entrena una regresión logística con validación cruzada. La línea gris es la sonda sobre todo el residual
(promedio por estudio). Se grafica el AUROC promedio sobre todos los hallazgos.
""")

code(r"""
def probe_curves(probing, title, ax):
    dense = probing["dense"]["image"]
    labels = list(dense)
    ks = [1, 2, 4, 8, 16]
    for name, v in probing["saes"].items():
        arch = arch_of(name)
        r = v["image"]
        y = [np.mean([r[l]["scores"][str(k)]["auroc"] for l in labels]) for k in ks]
        ax.plot(ks, y, marker=MARK[arch], color=COLOR[arch], alpha=0.75, lw=1.2,
                label=arch if arch not in ax.get_legend_handles_labels()[1] else None)
    ax.axhline(np.mean([d["auroc"] for d in dense.values()]), color="gray", ls="--", label="sonda densa")
    ax.set_xscale("log", base=2); ax.set_xticks(ks, ks); ax.set_xlabel("k latentes"); ax.set_ylabel("AUROC promedio")
    ax.set_title(f"{title} ({len(labels)} etiquetas)")

P_OPENI = load(RUN1 / "analysis" / "probing.json")
P_GR = load(RUN2 / "padchest-gr-probing.json")
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
probe_curves(P_OPENI, "Open-I, etiquetas MeSH", axes[0])
probe_curves(P_GR, "PadChest-GR, etiquetas de radiólogos", axes[1])
axes[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
""")

md(r"""
**Lectura.** Con un solo latente, las SAEs entrenadas en MedGemma leen cada hallazgo con AUROC ≈ 0.70 a 0.75;
con 16 igualan o superan la sonda densa (que usa el promedio por estudio, mientras las SAEs usan el máximo).
Ninguna arquitectura gana de forma consistente. Gemma Scope 2 queda claramente abajo. En PadChest-GR las
SAEs se entrenaron con **otro hospital** (Open-I) y aun así funcionan: los latentes generalizan.

Por hallazgo (PadChest-GR, k = 1): los dispositivos tienen un latente propio casi perfecto; los hallazgos
sutiles no los separa bien nadie, ni la sonda densa.
""")

code(r"""
dense = P_GR["dense"]["image"]
show = ["k64:matryoshka", "k64:topk", "k64:batchtopk", "j64:jumprelu", "gemma-scope:layer_17_width_16k_l0_medium"]
labels = sorted(dense, key=lambda l: -dense[l]["auroc"])
M = np.array([[dense[l]["auroc"] for l in labels]] +
             [[P_GR["saes"][s]["image"][l]["scores"]["1"]["auroc"] for l in labels] for s in show])
fig, ax = plt.subplots(figsize=(15, 3.6))
im = ax.imshow(M, aspect="auto", cmap="RdYlGn", vmin=0.5, vmax=1.0)
ax.set_yticks(range(len(show) + 1), ["sonda densa"] + ["Matryoshka 64", "TopK 64", "BatchTopK 64", "JumpReLU (L0 26)", "Gemma Scope medium"])
ax.set_xticks(range(len(labels)), [l.removeprefix("has_").replace("_", " ") for l in labels], rotation=75, fontsize=7)
plt.colorbar(im, ax=ax, label="AUROC (k = 1 para las SAEs)")
ax.set_title("PadChest-GR: AUROC por hallazgo, ordenado por la sonda densa"); ax.grid(False)
plt.tight_layout(); plt.show()
""")

md(r"""
## 4. Absorción por token

**Qué es.** En [Chanin et al. (2024)](https://arxiv.org/abs/2409.14507) una SAE tiene un latente para
"empieza con S", pero en el token "short" ese latente se calla y un latente propio de "short", que apunta en
la misma dirección, carga el concepto. Una explicación basada en el latente general falla en esos tokens
sin avisar.

**Nuestra versión.** Cada token del reporte es un ejemplo. El concepto general es una categoría de palabras y
los hijos son las palabras:

* **hallazgo**: effusion, consolidation, opacity, edema, nodules, fracture, scarring...
* **anatomía**: pleural, heart, lungs, spine, rib, aorta, bony...
* **lateralidad**: left, right, bilateral
* **negación**: no, without, negative

Una sonda densa sobre el residual da la dirección del concepto y dice qué tokens codifica el modelo como tal.
Los latentes principales son los pocos (1, 2 o 4) que mejor leen el concepto en entrenamiento. En los tokens de
evaluación: *se calla* = todos los principales en cero; *absorbido* = se calla y latentes alineados con la
dirección (coseno ≥ 0.1) cargan ≥40 % de la proyección.

(La versión por estudio de la corrida 1 dio 0 en todo: con el máximo por estudio el latente principal se
activa en casi todos los estudios y nunca queda en silencio.)
""")

code(r"""
def tok(layer):
    return load(RUN2 / ("token_absorption-llm.17.json" if layer == 17 else
                        f"openi-llm.{layer}/analysis/token_absorption-llm.{layer}.json"))

T17 = tok(17)
cats = list(T17["categories"])
names = sorted(T17["saes"], key=lambda n: (arch_of(n), L17.get(n, {}).get("l0", 0) if not n.startswith("gemma") else 0))
def label(n):
    if n.startswith("gemma"):
        return "Gemma Scope " + n.split("_l0_")[1]
    return f"{arch_of(n)} (L0 {L17[n]['l0']:.0f})"
A = np.array([[T17["saes"][n][c]["absorption_rate"] for c in cats] for n in names]) * 100
fig, ax = plt.subplots(figsize=(8.5, 6.5))
im = ax.imshow(A, cmap="Reds", vmin=0, vmax=20, aspect="auto")
for i in range(A.shape[0]):
    for j in range(A.shape[1]):
        ax.text(j, i, f"{A[i, j]:.1f}", ha="center", va="center", fontsize=8, color="black" if A[i, j] < 12 else "white")
ax.set_xticks(range(len(cats)), ["hallazgo", "anatomía", "lateralidad", "negación"], rotation=20)
ax.set_yticks(range(len(names)), [label(n) for n in names]); ax.grid(False)
plt.colorbar(im, ax=ax, label="% de tokens absorbidos")
ax.set_title("Absorción por token, capa 17")
plt.tight_layout(); plt.show()

d = T17["dense"]
table(["Categoría", "Tokens en eval (sonda densa los reconoce)", "Palabras hijas (n en eval)"],
      [(c, f"{d[c]['recognised']:.0%}", ", ".join(f"{w} ({n})" for w, n in d[c]["children"].items())) for c in cats])
""")

md(r"""
**Lectura.** La absorción crece cuando la SAE es más dispersa (L0 bajo) y depende de la arquitectura: la
JumpReLU con L0 14 absorbe 21 % de los tokens de anatomía y TopK con L0 32 un 6 %, mientras Matryoshka queda
en 0 a 2 % en todos los L0. Es lo que predice el diseño de Matryoshka: los primeros latentes del diccionario
deben reconstruir solos, así que guardan los conceptos generales en vez de partirlos en latentes por palabra.

¿Qué palabras se pierden? Las concretas: el latente general se calla y uno propio de la palabra toma su lugar.
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 3.8))
for ax, n in zip(axes, ["j32:jumprelu", "k32:topk"]):
    rows = [(f"{c[:4]}: {w}", v["absorption_rate"] * 100, v["n"])
            for c in cats for w, v in T17["saes"][n][c]["words"].items() if v["n"] and v["absorption_rate"] > 0]
    rows.sort(key=lambda r: -r[1])
    ax.barh([r[0] + f" (n={r[2]})" for r in rows][::-1], [r[1] for r in rows][::-1], color=COLOR[arch_of(n)])
    ax.set_xlim(0, 100); ax.set_xlabel("% de los tokens de la palabra absorbidos")
    ax.set_title(label(n))
plt.tight_layout(); plt.show()
""")

md(r"""
### Absorción por capa a L0 ≈ 64
""")

code(r"""
ES = {"finding": "hallazgo", "anatomy": "anatomía", "laterality": "lateralidad", "negation": "negación"}
fig, axes = plt.subplots(2, 4, figsize=(17, 6.4), sharey="row")
for row, (key, ylab) in enumerate([("miss_rate", "% que se calla"), ("absorption_rate", "% absorbido")]):
    for ax, c in zip(axes[row], cats):
        for arch in ["TopK", "BatchTopK", "Matryoshka", "JumpReLU", "Gemma Scope 2"]:
            xs, ys = [], []
            for L in (9, 17, 22, 29):
                t = tok(L)
                if not t:
                    continue
                for n, v in t["saes"].items():
                    is64 = n.startswith("k64:") or n.startswith("j64:") or "l0_medium" in n
                    if is64 and arch_of(n) == arch:
                        xs.append(L); ys.append(v[c][key] * 100)
            ax.plot(xs, ys, marker=MARK[arch], color=COLOR[arch], label=arch)
        ax.set_title(f"{ES[c]}: {ylab}"); ax.set_xticks([9, 17, 22, 29]); ax.set_xlabel("capa")
    axes[row][0].set_ylabel(ylab)
axes[0][0].legend(fontsize=8)
plt.tight_layout(); plt.show()

rows = []
for L in (9, 17, 22, 29):
    t = tok(L)
    if not t:
        rows.append((L, "pendiente", "", "", "", "")); continue
    for n, v in t["saes"].items():
        if n.startswith("k64:") or n.startswith("j64:") or "l0_medium" in n:
            rows.append((L, arch_of(n), *[f"{v[c]['miss_rate']:.0%} / {v[c]['absorption_rate']:.1%}" for c in cats]))
table(["Capa", "Arquitectura", "Hallazgo (se calla / absorbido)", "Anatomía", "Lateralidad", "Negación"], rows)
""")

md(r"""
**Lectura.** A L0 64 la absorción estricta es baja en todas las capas (≤ 5 %). La diferencia está en cuántas
veces se calla el latente general: en las capas 22 y 29, el latente de anatomía de Matryoshka se calla en 11 % y
7 % de los tokens, y los de TopK, BatchTopK y JumpReLU en 31 a 59 %. Cuando se calla y nadie lo absorbe, el
concepto queda repartido entre muchos latentes débiles: ningún latente dice "aquí hay una palabra de anatomía".
Gemma Scope casi nunca se calla, pero reconstruye mucho peor (sección 2).
""")

md(r"""
## 5. Conclusiones

1. **Reconstrucción: empate.** TopK, BatchTopK, Matryoshka y JumpReLU reconstruyen igual a L0 igual, en las
   cuatro capas, y conservan prácticamente toda la pérdida del modelo. La elección no se decide por
   reconstrucción.
2. **Diccionario: gana Matryoshka.** Menos latentes muertos que TopK, casi nada de absorción en la capa 17 en
   todos los L0 (TopK y JumpReLU absorben conceptos generales cuando son muy dispersas), y su latente general
   de anatomía se calla mucho menos en las capas profundas (7 a 11 % contra 31 a 59 %).
3. **Gemma Scope 2 no alcanza para imagen médica.** Reconstruye peor (sobre todo tokens de imagen) y sus
   latentes leen peor los hallazgos. Hay que entrenar SAEs propias sobre MedGemma.
4. **Los latentes generalizan entre hospitales.** SAEs entrenadas en Open-I leen hallazgos de PadChest-GR:
   dispositivos y cardiomegalia muy bien; nódulos y hallazgos sutiles mal, igual que la sonda densa.

**Límites.**

* Una semilla por SAE; faltan barras de error entre semillas.
* Algunas palabras tienen pocos casos en evaluación ("fracture" 15, "rib" 20).
* La JumpReLU quedó más dispersa que su objetivo; la comparación justa es a L0 parecido.
* La absorción se midió en palabras del reporte (que están en la entrada). Falta medirla en hallazgos
  visuales sobre tokens de imagen, con las cajas de PadChest-GR.
* Las sondas en texto no se muestran: con el reporte en la entrada solo leen las palabras.

**Siguientes pasos.** Varias semillas; absorción sobre la imagen con las cajas de PadChest-GR; Gemma 3 4B-it
como control no médico; MIMIC-CXR y CheXpert Plus; comparación inglés y español con PadChest-GR.
""")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
out = Path(__file__).with_name("resultados_runs_1_2.ipynb")
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print(f"wrote {out}")
