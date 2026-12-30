"""Generate notebooks/resultados_run3.ipynb (python notebooks/make_run3.py). Runs on a laptop
from the JSON results of runs 1-3 (no GPU, no activations)."""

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


def note(s):
    md("\n".join("> " + line if line else ">" for line in s.strip("\n").split("\n")))


md(r"""
# Corrida 3: semillas, absorción en la imagen, inglés vs español e intervenciones

MedGemma 4B, capa 17 del flujo residual. Cuatro preguntas, cada una para cerrar un hueco de las corridas 1 y 2:

1. **¿Son reales las diferencias entre arquitecturas?** Las corridas 1 y 2 entrenaron una sola SAE por
   configuración. Aquí se reentrenan TopK, BatchTopK, Matryoshka (L0 32 y 64) y JumpReLU (mismos coeficientes
   calibrados) con **dos semillas más** (semillas 1 y 2; la corrida 1 es la semilla 0). Mismos datos (Open-I,
   10 M de tokens), mismo presupuesto. Se repiten reconstrucción, absorción por token y sondas en PadChest-GR.
2. **Absorción en la imagen.** La absorción de la corrida 2 se midió en las *palabras* del reporte. Aquí se mide
   en los **parches de la imagen**, usando las cajas que dibujaron los radiólogos de PadChest-GR: dentro de la caja
   de un hallazgo, ¿se enciende el latente de ese hallazgo, o se calla y otro latente carga la señal?
3. **Inglés vs español.** PadChest-GR trae cada reporte en los dos idiomas. Se extraen las activaciones con el
   reporte en español y se compara con el inglés: ¿las SAEs (entrenadas solo con reportes en inglés) reconstruyen
   igual de bien el español? ¿los mismos latentes codifican "derrame" y "effusion"?
4. **Intervención causal.** Si un latente realmente representa "marcapasos", apagarlo debería hacer que MedGemma
   deje de mencionarlo en el reporte, y encenderlo en una radiografía normal debería hacer que lo mencione.
""")

md(r"""
<a id="arquitecturas"></a>
## Las arquitecturas que comparamos

![Arquitecturas de SAE: TopK, BatchTopK, JumpReLU y Matryoshka](figs/arquitecturas.png)

*Figura generada con `notebooks/make_fig_arquitecturas.py`.*
""")

md(r"""
## Descubrimientos principales (adelanto)

**Lo más interesante**

1. **Prueba causal.** Apagar los 16 latentes de marcapasos hace que MedGemma deje de mencionarlo (75 % → 5 %);
   un latente de control no cambia nada. El modelo no se vuelve "ciego": describe "esternotomía y clips
   quirúrgicos". La SAE separó *"veo metal"* de *"es un marcapasos"*.
   [→ tabla](#intervencion) · [→ ejemplo](#ejemplos)
   - Asimetría: apagar borra el hallazgo, pero encenderlo (hasta 20×) no lo crea. Los latentes son
     **necesarios pero no suficientes**; en texto el *steering* suele funcionar, aquí no. [→ dosis-respuesta](#dosis)
2. **Matryoshka: la mejor para interpretar, no para reconstruir** (con 3 semillas). No gana en reconstrucción
   ni detección, pero no absorbe, desperdicia menos latentes y se calla menos dentro de la lesión.
   [→ latentes muertos](#recon) · [→ absorción por token](#absorcion-token) · [→ imagen](#imagen) · [→ sondas](#sondas-gr)
3. **Advertencia metodológica.** La absorción de TopK/JumpReLU va de 2 % a 24 % solo con cambiar la semilla:
   un número de absorción de una sola SAE no es confiable. [→ puntos por semilla](#absorcion-token)

**Curioso, pero hay que verificar**

- **No hay absorción en la imagen, solo en el texto.** Sería nuevo (nadie la había medido con cajas de
  radiólogos), pero hay que descartar que la métrica sea poco sensible en parches.
  [→ resumen](#imagen) · [→ por hallazgo](#imagen-por-hallazgo)
- **Latente 9742 (TopK):** mejor detector de derrame en la imagen y uno de los principales para "effusion" y
  "derrame" en el texto: multimodal y bilingüe a la vez. [→ evidencia](#latente-9742)
- **SAEs entrenadas solo en inglés sirven en español:** útil para hospitales hispanohablantes.
  [→ reconstrucción y sondas](#en-es) · [→ pares de palabras](#pares-palabras)

**Lo débil (no sobrevender)**

- Intervención con pocos estudios (11–40 por hallazgo; 20 con marcapasos) y menciones por palabras clave.
  [→ tabla](#intervencion)
- Una sola capa (17) y un solo modelo. [→ límites](#conclusiones)
- La sonda nasogástrica casi no se menciona de base (27 %): poca señal. [→ tabla](#intervencion)

**Para convertirlo en paper**

1. Curva de cuántos latentes hay que apagar (1, 2, 4, 8, 16, 32) para borrar el hallazgo, TopK vs Matryoshka.
2. Más estudios por hallazgo y un juez más fino que palabras clave (un LLM que lea el reporte).
3. Prueba de sensibilidad de la absorción en imagen (absorción plantada), para poder afirmar que no existe.

[→ conclusiones completas](#conclusiones)

**Mensaje para los asesores:** Matryoshka da los latentes más confiables, y ya mostramos que esos latentes
controlan causalmente lo que escribe MedGemma.
""")

code(r"""
import json
import os
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown, display

RUN1 = Path(os.environ.get("RUN1", "../runs/openi"))
RUN2 = Path(os.environ.get("RUN2", "../runs/run2"))
RUN3 = Path(os.environ.get("RUN3", "../runs/run3"))
# Si faltan, se bajan del bucket cifrado (sin pesos ni activaciones):
#   rclone copy b2crypt:runs/run3 ../runs/run3 --exclude "*.safetensors"

ARCH = {"topk": "TopK", "batchtopk": "BatchTopK", "matryoshka": "Matryoshka", "jumprelu": "JumpReLU"}
COLOR = {"TopK": "#4C72B0", "BatchTopK": "#DD8452", "Matryoshka": "#55A868", "JumpReLU": "#C44E52",
         "Gemma Scope 2": "#8172B3"}
MARK = {"TopK": "o", "BatchTopK": "s", "Matryoshka": "D", "JumpReLU": "^", "Gemma Scope 2": "x"}
CFGS = ["k32:topk", "k32:batchtopk", "k32:matryoshka", "j32:jumprelu",
        "k64:topk", "k64:batchtopk", "k64:matryoshka", "j64:jumprelu"]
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


def nice(name):
    if name.startswith("gemma-scope"):
        return "Gemma Scope 2 (" + name.split("_l0_")[-1] + ")"
    cfg, arch = name.split("/")[-1].split(":")
    return f"{ARCH[arch]} {cfg}"


def fmt(m, s, d=3):
    return f"{m:.{d}f} ± {s:.{d}f}" if s == s else f"{m:.{d}f}"


def ms(xs):
    xs = [x for x in xs if x is not None and x == x]
    if not xs:
        return float("nan"), float("nan")
    return float(np.mean(xs)), float(np.std(xs, ddof=1)) if len(xs) > 1 else float("nan")


SEED_DIRS = {0: RUN1 / "compare-llm.17", 1: RUN3 / "seeds/seed1", 2: RUN3 / "seeds/seed2"}
TOKEN = {0: load(RUN2 / "token_absorption-llm.17.json"),
         1: load(RUN3 / "seeds/token_absorption-seed1.json"),
         2: load(RUN3 / "seeds/token_absorption-seed2.json")}
PROBE = {0: load(RUN2 / "padchest-gr-probing.json"),
         1: load(RUN3 / "gr-seed1/analysis/probing.json"),
         2: load(RUN3 / "gr-seed2/analysis/probing.json")}
def load_image(seed):
    # un archivo por semilla, o varias partes (semilla 0: una por GPU) que se juntan
    files = [RUN3 / f"seeds/image_absorption-seed{seed}.json"]
    files += sorted((RUN3 / "seeds/parts").glob(f"image_absorption-seed{seed}-*.json"))
    out = None
    for f in files:
        d = load(f)
        if not d:
            continue
        if out is None:
            out = d
        else:
            out["saes"].update(d["saes"]); out["summary"].update(d["summary"])
    return out


IMAGE = {s: load_image(s) for s in (0, 1, 2)}
ENES = load(RUN3 / "padchest-gr-es/analysis/en_es-llm.17.json")
INTER = load(RUN3 / "intervene/intervene-llm.17.json")
print("semillas con resultados:",
      {s: (d / "k64/results.json").exists() for s, d in SEED_DIRS.items()},
      "| token:", [s for s, v in TOKEN.items() if v], "| sondas:", [s for s, v in PROBE.items() if v],
      "| imagen:", [s for s, v in IMAGE.items() if v], "| EN/ES:", ENES is not None,
      "| intervención:", INTER is not None)
""")

note(r"""
- Revisamos si lo de las corridas 1 y 2 aguanta: otras semillas, la imagen, el español y una prueba causal.
- No cambiamos modelo ni datos.

*Por qué:* reusamos las activaciones guardadas de MedGemma; solo se reentrenan SAEs y se corren análisis nuevos.
""")

md(r"""
## 1. Semillas: ¿las diferencias entre arquitecturas sobreviven a otra inicialización?

Cada número es **media ± desviación estándar sobre 3 semillas** (0, 1, 2). Una diferencia entre arquitecturas
que es menor que la variación entre semillas no es una diferencia.

<a id="recon"></a>
### 1.1 Reconstrucción (Open-I, evaluación)
""")

code(r"""
def recon(seed, cfg):
    k, arch = cfg.split(":")
    r = load(SEED_DIRS[seed] / k / "results.json")
    if not r or arch not in r:
        return None
    x = r[arch]["reconstruction"]
    return {"ev": x["all"]["explained_variance"], "ev_img": x["image"]["explained_variance"],
            "ev_txt": x["text"]["explained_variance"], "l0": x["all"]["l0"], "dead": x["all"]["dead_fraction"]}


rows = []
for cfg in CFGS:
    vals = [recon(s, cfg) for s in (0, 1, 2)]
    vals = [v for v in vals if v]
    if not vals:
        continue
    row = [nice(cfg), len(vals)]
    for key, d in (("l0", 1), ("ev", 4), ("ev_img", 4), ("ev_txt", 4), ("dead", 3)):
        row.append(fmt(*ms([v[key] for v in vals]), d))
    rows.append(row)
table(["SAE", "semillas", "L0", "EV", "EV imagen", "EV texto", "muertos"], rows)
""")

note(r"""
- Las semillas casi no cambian la reconstrucción; las arquitecturas siguen empatadas.
- Matryoshka desperdicia menos latentes (13 % muertos vs 29 % TopK, 55 % JumpReLU).

*Por qué (probable):* en Matryoshka los primeros latentes deben reconstruir solos, así que casi todos reciben gradiente;
en TopK/JumpReLU un latente que pierde la competencia al inicio deja de activarse y ya no aprende.
""")

md(r"""
<a id="absorcion-token"></a>
### 1.2 Absorción por token (palabras del reporte), por semilla

Misma medición que en la corrida 2: tasa de **absorción** (el latente principal de la categoría se calla y otro
latente alineado carga la señal) y de **silencio** (*miss*: el latente principal se calla, con o sin absorción).
Barras = media de 3 semillas; puntos = cada semilla.
""")

code(r"""
cats = ["finding", "anatomy", "laterality", "negation"]
cat_es = {"finding": "hallazgo", "anatomy": "anatomía", "laterality": "lateralidad", "negation": "negación"}
fig, axes = plt.subplots(2, 4, figsize=(18, 7), sharey="row")
for row, key in enumerate(("absorption_rate", "miss_rate")):
    for ax, c in zip(axes[row], cats):
        for i, cfg in enumerate(CFGS):
            pts = [TOKEN[s]["saes"][cfg][c][key] for s in (0, 1, 2)
                   if TOKEN[s] and cfg in TOKEN[s]["saes"]]
            if not pts:
                continue
            col = COLOR[arch_of(cfg)]
            ax.bar(i, np.mean(pts), color=col, alpha=0.75 if cfg.startswith(("k32", "j32")) else 0.45)
            ax.scatter([i] * len(pts), pts, color="k", s=10, zorder=3)
        ax.set_xticks(range(len(CFGS)), [nice(c) for c in CFGS], rotation=60, ha="right", fontsize=8)
        ax.set_title(f"{cat_es[c]}: {'absorción' if row == 0 else 'silencio (miss)'}")
axes[0, 0].set_ylabel("tasa de absorción"); axes[1, 0].set_ylabel("tasa de silencio")
fig.tight_layout(); plt.show()

rows = []
for cfg in CFGS:
    r = [nice(cfg)]
    for c in cats:
        r.append(fmt(*ms([100 * TOKEN[s]["saes"][cfg][c]["absorption_rate"] for s in (0, 1, 2)
                          if TOKEN[s] and cfg in TOKEN[s]["saes"]]), 1))
    rows.append(r)
display(Markdown("**Absorción por token (%), media ± d.e. sobre semillas**"))
table(["SAE"] + [cat_es[c] for c in cats], rows)
""")

note(r"""
- Matryoshka no absorbe con ninguna semilla.
- TopK y JumpReLU a L0 bajo sí, pero cuánto depende mucho de la semilla.

*Por qué:* con pocos latentes activos conviene un latente específico ("spine") que reemplace al general
("anatomía"); qué palabras se separan así depende de la inicialización. Matryoshka obliga a que el latente
general siga existiendo en el prefijo, por eso no se calla.
""")

md(r"""
<a id="sondas-gr"></a>
### 1.3 Sondas dispersas en PadChest-GR (etiquetas de radiólogo), por semilla

AUROC media sobre los 43 hallazgos con un solo latente (k = 1) y con 16 (k = 16), filas de imagen.
""")

code(r"""
def probe_mean(p, cfg, k):
    if not p or cfg not in p["saes"]:
        return None
    labs = p["saes"][cfg]["image"]
    return float(np.mean([v["scores"][str(k)]["auroc"] for v in labs.values()]))


rows = []
for cfg in CFGS:
    r = [nice(cfg)]
    for k in (1, 4, 16):
        r.append(fmt(*ms([probe_mean(PROBE[s], cfg, k) for s in (0, 1, 2)])))
    rows.append(r)
table(["SAE", "AUROC k=1", "AUROC k=4", "AUROC k=16"], rows)

fig, ax = plt.subplots(figsize=(8, 3.8))
for i, cfg in enumerate(CFGS):
    pts = [probe_mean(PROBE[s], cfg, 1) for s in (0, 1, 2)]
    pts = [p for p in pts if p is not None]
    ax.bar(i, np.mean(pts) if pts else 0, color=COLOR[arch_of(cfg)], alpha=0.6)
    ax.scatter([i] * len(pts), pts, color="k", s=12, zorder=3)
gs = probe_mean(PROBE[0], "gemma-scope:layer_17_width_16k_l0_medium", 1)
if gs:
    ax.axhline(gs, color=COLOR["Gemma Scope 2"], ls="--", label="Gemma Scope 2 medium")
    ax.legend(loc="lower right")
ax.set_xticks(range(len(CFGS)), [nice(c) for c in CFGS], rotation=45, ha="right")
ax.set_ylim(0.6, 0.8); ax.set_ylabel("AUROC media, k = 1"); ax.set_title("PadChest-GR, un latente por hallazgo")
fig.tight_layout(); plt.show()
""")

note(r"""
- Para detectar hallazgos todas son casi iguales (≤ 0.02 AUROC).
- Gemma Scope queda abajo.

*Por qué:* la información está en el residual de MedGemma (la sonda densa llega a ~0.8); cualquier SAE razonable
la expone. Gemma Scope se entrenó con texto general, no con radiografías.
""")

md(r"""
<a id="imagen"></a>
## 2. Absorción en la imagen, con las cajas de los radiólogos

Para cada hallazgo con cajas (y para grupos: dispositivos, pleura, opacidades, aorta, columna/costillas):

* **Parche positivo**: un parche de la rejilla de 16 × 16 cubierto al menos al 50 % por una caja del hallazgo (o
  que contiene su centro). **Negativo**: cualquier parche de un estudio sin ese hallazgo.
* Sonda densa a nivel parche → dirección del concepto. Latentes principales de cada SAE (como en la corrida 2).
* En los parches positivos que la sonda densa reconoce: **silencio** = los latentes principales no se activan;
  **absorción** = silencio y otro latente alineado con la dirección carga ≥ 40 % de la señal.
* **Localización**: qué fracción de la activación de los latentes principales cae dentro de las cajas, dividida
  por la fracción del área que ocupan las cajas (1 = al azar; > 1 = se concentra en la lesión).
""")

code(r"""
if IMAGE[0]:
    summ = IMAGE[0]["summary"]
    names = [n for n in summ]
    rows = [[nice(n), f"{summ[n]['mean_k1_auroc']:.3f}", f"{100 * summ[n]['mean_miss_rate']:.1f}",
             f"{100 * summ[n]['mean_absorption_rate']:.1f}", f"{summ[n]['mean_ratio']:.2f}",
             f"{summ[n]['mean_pointing']:.2f}"] for n in names]
    display(Markdown("**Semilla 0 (SAEs de la corrida 1) y Gemma Scope, promedio sobre conceptos**"))
    table(["SAE", "AUROC k=1 (parche)", "silencio %", "absorción %", "localización (×azar)", "pointing"], rows)
else:
    print("sin resultados de imagen")
""")

code(r"""
def image_metric(seed, cfg, key):
    d = IMAGE[seed]
    if not d:
        return None
    for name, v in d["summary"].items():
        if name.split("/")[-1] == cfg:
            return v[key]
    return None


fig, axes = plt.subplots(1, 3, figsize=(18, 4.2))
for ax, (key, title) in zip(axes, [("mean_absorption_rate", "absorción en parches"),
                                   ("mean_miss_rate", "silencio en parches"),
                                   ("mean_ratio", "localización (×azar)")]):
    for i, cfg in enumerate(CFGS):
        pts = [image_metric(s, cfg, key) for s in (0, 1, 2)]
        pts = [p for p in pts if p is not None]
        if pts:
            ax.bar(i, np.mean(pts), color=COLOR[arch_of(cfg)], alpha=0.6)
            ax.scatter([i] * len(pts), pts, color="k", s=12, zorder=3)
    g = image_metric(0, "gemma-scope:layer_17_width_16k_l0_medium", key) if IMAGE[0] else None
    if g is not None:
        ax.axhline(g, color=COLOR["Gemma Scope 2"], ls="--", label="Gemma Scope 2 medium")
        ax.legend(fontsize=8)
    ax.set_xticks(range(len(CFGS)), [nice(c) for c in CFGS], rotation=45, ha="right", fontsize=8)
    ax.set_title(title + " (media de conceptos; puntos = semillas)")
fig.tight_layout(); plt.show()
""")

md(r"""
<a id="imagen-por-hallazgo"></a>
#### Absorción en la imagen por hallazgo
""")

code(r"""
# Por concepto: absorción en parches para las SAEs de L0 64 (semilla 0) y Gemma Scope
if IMAGE[0]:
    d = IMAGE[0]
    show = [n for n in d["saes"] if n.split("/")[-1] in ("k64:topk", "k64:batchtopk", "k64:matryoshka",
            "j64:jumprelu", "k32:topk", "k32:matryoshka", "j32:jumprelu")] + \
           [n for n in d["saes"] if "medium" in n]
    concepts = sorted(d["concepts"], key=lambda c: -d["concepts"][c]["n_eval_pos"])
    concepts = [c for c in concepts if d["concepts"][c]["n_eval_pos"] >= 30][:30]
    M = np.array([[100 * (d["saes"][n].get(c, {}).get("absorption_rate") or 0) for n in show] for c in concepts])
    fig, ax = plt.subplots(figsize=(1.1 * len(show) + 3, 0.32 * len(concepts) + 1.5))
    im = ax.imshow(M, cmap="Reds", vmin=0, vmax=max(10, M.max()), aspect="auto")
    ax.set_xticks(range(len(show)), [nice(n) for n in show], rotation=40, ha="right")
    ax.set_yticks(range(len(concepts)),
                  [f"{c} (n={d['concepts'][c]['n_eval_pos']})" for c in concepts], fontsize=8)
    for i in range(len(concepts)):
        for j in range(len(show)):
            if M[i, j] >= 1:
                ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=7)
    plt.colorbar(im, ax=ax, label="% de parches positivos absorbidos")
    ax.set_title("Absorción en la imagen por hallazgo (semilla 0)")
    fig.tight_layout(); plt.show()
""")

note(r"""
- En la imagen no hay absorción: si el latente se calla dentro de la caja, ningún otro lo reemplaza.
- Matryoshka detecta mejor el hallazgo en el parche y se calla menos dentro de la lesión.
- Todas se concentran 4–6× en la caja de los radiólogos.

*Por qué (hipótesis):* la absorción aparece cuando hay subcasos muy frecuentes que conviene separar (palabras concretas);
en los parches cada hallazgo varía de forma continua, sin subcasos. Los latentes generales de Matryoshka
cubren más parches de la lesión, pero por eso sus mapas son un poco más difusos.
""")

md(r"""
<a id="en-es"></a>
## 3. Inglés vs español (PadChest-GR)

La misma radiografía, el mismo prompt en inglés, y el reporte del radiólogo en inglés o en español (*teacher
forcing*). Solo cambian los tokens del reporte. Las SAEs propias se entrenaron con reportes **en inglés** (Open-I);
Gemma Scope se entrenó con texto general multilingüe.
""")

code(r"""
if ENES:
    rows = []
    for n, v in ENES["saes"].items():
        r = v["recon"]
        rows.append([nice(n), f"{r['en']['explained_variance']:.3f}", f"{r['es']['explained_variance']:.3f}",
                     f"{r['en']['l0']:.0f}", f"{r['es']['l0']:.0f}"])
    display(Markdown("**Reconstrucción en los tokens del reporte**"))
    table(["SAE", "EV inglés", "EV español", "L0 inglés", "L0 español"], rows)
    if "tokens_per_word" in ENES:
        display(Markdown(f"Tokens por palabra: `{ENES['tokens_per_word']}`"))
else:
    print("sin resultados EN/ES")
""")

code(r"""
if ENES:
    dirs = ["en_en", "es_es", "en_es", "es_en"]
    lab_dir = {"en_en": "EN→EN", "es_es": "ES→ES", "en_es": "EN→ES (transfer)", "es_en": "ES→EN (transfer)"}
    fig, axes = plt.subplots(1, 2, figsize=(16, 4.2))
    names = list(ENES["saes"])
    for ax, k in zip(axes, ("1", "16")):
        w = 0.2
        for j, dname in enumerate(dirs):
            vals = []
            for n in names:
                pr = ENES["saes"][n]["probe"]
                xs = [v[k][dname] for v in pr.values() if k in v and v[k].get(dname) is not None]
                vals.append(np.mean(xs) if xs else np.nan)
            ax.bar(np.arange(len(names)) + (j - 1.5) * w, vals, w, label=lab_dir[dname])
        ax.set_xticks(range(len(names)), [nice(n) for n in names], rotation=40, ha="right", fontsize=8)
        ax.set_ylim(0.5, 1.0); ax.set_title(f"Sondas de texto, k = {k}: AUROC media sobre hallazgos")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.tight_layout(); plt.show()
""")

md(r"""
<a id="pares-palabras"></a>
#### Pares de palabras inglés / español
""")

code(r"""
if ENES:
    n0 = next((n for n in ENES["saes"] if n.endswith("k64:topk")), next(iter(ENES["saes"])))
    rows = []
    for key, words in ENES["pairs"].items():
        cells = [f"{words['en'][0]} / {words['es'][0]}"]
        for n in [m for m in ENES["saes"] if m.split(":")[0].endswith(("k64", "j64")) or "medium" in m]:
            w = ENES["saes"][n]["words"].get(key)
            if not w:
                cells.append("–"); continue
            cells.append(("✔ " if w.get("same_top1") else "✘ ") + f"J5={w.get('jaccard@5', float('nan')):.2f}")
        rows.append(cells)
    hdr = [nice(m) for m in ENES["saes"] if m.split(":")[0].endswith(("k64", "j64")) or "medium" in m]
    display(Markdown("**Pares de palabras: ¿el mejor latente es el mismo en inglés y en español?** "
                     "(✔ = mismo latente top-1; J5 = Jaccard de los 5 mejores)"))
    table(["par EN/ES"] + hdr, rows)
""")

md(r"""
<a id="latente-9742"></a>
#### Un latente de imagen y de texto: 9742 (TopK L0 64)

El mejor latente para derrame pleural en los **parches de la imagen** (sonda de PadChest-GR, k = 1) también está
entre los mejores para la **palabra** "effusion" en inglés y "derrame" en español.
""")

code(r"""
lat_img = PROBE[0]["saes"]["k64:topk"]["image"]["has_pleural_effusion"]
w = ENES["saes"]["k64:topk"]["words"]["effusion"] if ENES else None
table(["dónde", "mejores latentes (en orden)", "AUROC k=1"], [
    ["imagen: derrame pleural (PadChest-GR)", lat_img["latents"][:5], f"{lat_img['scores']['1']['auroc']:.3f}"],
    ["texto: 'effusion' (inglés)", w["en_top"] if w else "–", f"{w['auroc_en_latent_on_en']:.3f}" if w else "–"],
    ["texto: 'derrame' (español)", w["es_top"] if w else "–", f"{w['auroc_es_latent_on_es']:.3f}" if w else "–"],
])
""")

note(r"""
- Las SAEs entrenadas solo en inglés funcionan casi igual en español.
- Lo que aprende una sonda en inglés sirve en español.

*Por qué:* MedGemma (base Gemma 3, multilingüe) representa "derrame" y "effusion" en direcciones parecidas a la
mitad del modelo; las SAEs aprenden esas direcciones, no las palabras. La caída pequeña viene de que el español se
parte en más tokens (1.7 vs 1.3 por palabra; hipótesis, no medido).
""")

md(r"""
<a id="intervencion"></a>
## 4. Intervención causal sobre el reporte que escribe MedGemma

Generación greedy con el prompt de siempre. Las ediciones conservan el error de la SAE: solo se cambia la
contribución del decoder del latente editado, en la capa 17.

* **En estudios con el hallazgo**: apagar el latente del hallazgo (en los parches de la imagen, o en todos los
  tokens), apagar los 3 o los 16 mejores latentes de la sonda, o apagar un latente **de control** con la misma
  frecuencia de activación.
* **En estudios normales**: fijar el latente en todos los parches a su percentil 99 en estudios positivos, y a 2,
  5, 10 y 20 veces eso (curva dosis-respuesta).
* Métrica: fracción de reportes que **afirman** el hallazgo (palabras clave y sinónimos, sin negación).
""")

code(r"""
if INTER:
    rows = []
    for label, e in INTER["concepts"].items():
        for n, v in e["saes"].items():
            c = v["conditions"]
            cell = lambda k: f"{c[k]['rate']:.2f}" if k in c else "–"
            rows.append([label.removeprefix("has_"), nice(n), len(e["ids"]),
                         f"{e['baseline_positive']['rate']:.2f}", cell("ablate"), cell("ablate_all"),
                         cell("ablate_top3"), cell("ablate_top16"), cell("ablate_top16_all"),
                         cell("ablate_control")])
    display(Markdown("**Estudios con el hallazgo: fracción de reportes que lo mencionan**"))
    table(["hallazgo", "SAE", "n", "base", "apagar (imagen)", "apagar (todo)", "top-3", "top-16",
           "top-16 (todo)", "control"], rows)
else:
    print("sin resultados de intervención")
""")

md(r"""
<a id="dosis"></a>
#### Encender el latente en estudios normales (dosis-respuesta)
""")

code(r"""
if INTER:
    labels = list(INTER["concepts"])
    fig, axes = plt.subplots(1, len(labels), figsize=(4.5 * len(labels), 3.6), sharey=True)
    for ax, label in zip(np.atleast_1d(axes), labels):
        e = INTER["concepts"][label]
        for n, v in e["saes"].items():
            c = v["conditions"]
            xs, ys, lo, hi = [0], [e["baseline_normal"]["rate"]], [], []
            for m, k in ((1, "steer_p99"), (2, "steer_2x"), (5, "steer_5x"), (10, "steer_10x"), (20, "steer_20x")):
                if k in c:
                    xs.append(m); ys.append(c[k]["rate"])
            ax.plot(xs, ys, marker=MARK[arch_of(n)], color=COLOR[arch_of(n)], label=nice(n))
        ax.set_xscale("symlog", linthresh=1); ax.set_xticks([0, 1, 2, 5, 10, 20], ["0", "p99", "2×", "5×", "10×", "20×"])
        ax.set_title(label.removeprefix("has_") + " en estudios normales"); ax.set_ylim(-0.05, 1.05)
        ax.set_xlabel("valor fijado del latente")
    np.atleast_1d(axes)[0].set_ylabel("fracción de reportes que lo mencionan")
    np.atleast_1d(axes)[0].legend(fontsize=8)
    fig.tight_layout(); plt.show()
""")

md(r"""
<a id="ejemplos"></a>
#### Ejemplos: reporte original vs editado
""")

code(r"""
# Ejemplos: el mismo estudio, reporte original vs editado (primero las ablaciones de 16 latentes,
# luego cualquier condición que haya cambiado la mención)
ORDER = ["ablate_top16", "ablate_top16_all", "ablate_top3", "ablate", "ablate_all",
         "steer_20x", "steer_10x", "steer_5x"]
if INTER:
    for label, e in INTER["concepts"].items():
        shown = 0
        for n, v in e["saes"].items():
            c = v["conditions"]
            for k in ORDER:
                ex = (c.get(k) or {}).get("examples") or []
                if ex and shown < 1:
                    x = ex[0]
                    display(Markdown(
                        f"#### {label.removeprefix('has_')} · {nice(n)} · `{k}`\n\n"
                        f"**Original:** {x.get('baseline', '')[:700]}\n\n"
                        f"**Editado:** {x.get('edited', '')[:700]}"))
                    shown += 1
""")

note(r"""
- Apagar un latente no borra el marcapasos del reporte; apagar 16 sí (75 % → 5 %). Un latente al azar no hace nada.
- Sin esos latentes MedGemma ve "esternotomía y clips": ve metal, no el dispositivo.
- Encender el latente en una placa normal no hace que lo invente.

*Por qué:* el concepto está repartido en varios latentes (redundancia). Cardiomegalia y derrame necesitan apagarse
también en el texto porque los tokens del reporte ya leyeron la imagen antes de la capa 17. Que encender uno
solo no baste es hipótesis: el modelo probablemente también necesita la evidencia visual de otras capas.
""")

md(r"""
<a id="conclusiones"></a>
## 5. Conclusiones

**1. Semillas: qué diferencias son reales.**
* La reconstrucción casi no varía entre semillas (± 0.0003 de EV). Las arquitecturas siguen empatadas en EV
  (diferencias ≤ 0.007), aunque el orden se repite: TopK ≥ BatchTopK ≥ Matryoshka.
* **Latentes muertos: diferencia robusta.** Matryoshka 13 % (L0 64) y 21 % (L0 32), contra TopK 29 % / 35 % y
  JumpReLU 55–71 %.
* **Absorción por token: Matryoshka ≈ 0 % con las tres semillas** (en las cuatro categorías y en los dos L0).
  En TopK y JumpReLU a L0 bajo la absorción de anatomía es real pero **varía mucho con la semilla**
  (TopK 32: 10 ± 10 %; JumpReLU 14: 17 ± 10 %). El *nivel* de absorción de una sola SAE no es confiable; la
  conclusión "Matryoshka no absorbe y las demás sí, a L0 bajo" sí lo es.
* Sondas en PadChest-GR: diferencias de ≤ 0.02 AUROC, pequeñas pero estables (d.e. ≈ 0.002–0.005). Con un
  latente, TopK y JumpReLU quedan ligeramente arriba de Matryoshka (0.73 vs 0.72).

**2. Absorción en la imagen.**
* Con la definición de Chanin et al. la absorción en parches es **≈ 0 % para todas las SAEs**: cuando el
  latente principal se calla dentro de la caja, ningún otro latente alineado toma su lugar.
* Lo que sí distingue: **Matryoshka detecta mejor el hallazgo en el parche** (AUROC k = 1 de 0.79 contra
  0.70–0.76) y **se calla menos dentro de las cajas** (10 % contra 14–27 %), en las tres semillas. A cambio, sus
  mapas son un poco menos concentrados (4× el azar contra 5–6×), porque sus latentes principales son más generales.
* Todas las SAEs propias se concentran 4–6× más en la caja del radiólogo que al azar; Gemma Scope 2.9×.

**3. Inglés vs español.**
* Las SAEs entrenadas solo con reportes en inglés **reconstruyen el español casi igual** (EV 0.92 vs 0.94).
  Gemma Scope reconstruye mejor el español que el inglés, pero queda por debajo de las nuestras en ambos.
* Las sondas **transfieren entre idiomas**: entrenadas en inglés y evaluadas en español pierden poco (k = 16:
  0.97–0.99). El modelo representa los hallazgos de forma en gran parte independiente del idioma.
* Para palabras concretas el latente principal coincide en ~50–70 % de los pares (dispositivos, columna,
  lateralidad sí; atelectasia, infiltrado, "lung/pulmonar" no). El español usa 1.7 tokens por palabra contra 1.3.

**4. Intervención causal.**
* **Apagar un solo latente casi no cambia el reporte**: el concepto está repartido en varios latentes.
* **Apagar los 16 latentes de la sonda sí lo borra**: marcapasos 75 % → 5 % (TopK) / 15 % (Matryoshka); con
  todos los tokens, 0 %. Un latente de control con la misma frecuencia no cambia nada. En el ejemplo, MedGemma deja
  de ver el marcapasos y describe "esternotomía y clips quirúrgicos": sigue viendo metal, pero no el dispositivo.
* Cardiomegalia y derrame bajan (70 % → 23–28 %, 65 % → 10–15 %) solo si se apagan en todos los tokens: el
  texto ya recogió la información desde capas anteriores.
* **Encender** un latente en estudios normales (hasta 20× su p99) **no induce** el hallazgo: la causalidad es
  necesaria pero no suficiente desde la capa 17.

**Límites.** Una sola capa (17) y un solo modelo; 11–40 estudios por hallazgo en la intervención; menciones
detectadas por palabras clave; la absorción en imagen depende de reglas de caja → parche (≥ 50 % de la celda).
""")

note(r"""
- Matryoshka no gana en reconstrucción ni detección, pero es la más confiable para interpretar.
- Ya hay evidencia causal de que los latentes controlan lo que escribe el modelo.

*Por qué:* interpretar requiere que el latente de un concepto se active siempre que el concepto está (sin
absorción ni silencio); eso es justo lo que mejora la estructura anidada de Matryoshka.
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
out = Path(__file__).with_name("resultados_run3.ipynb")
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print(f"wrote {out}")
