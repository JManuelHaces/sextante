"""Draw notebooks/figs/arquitecturas.png: the SAE architectures compared in runs 1-3 (Spanish).

python notebooks/make_fig_arquitecturas.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

COLOR = {"TopK": "#4C72B0", "BatchTopK": "#DD8452", "Matryoshka": "#55A868", "JumpReLU": "#C44E52"}
GRAY = "#d0d0d0"
INK = "#333333"
rng = np.random.default_rng(3)
N = 16  # latents drawn (the real SAEs have 16,384)


def box(ax, x, y, w, h, text, fc="#f4f4f4", ec="#888888", size=10, weight="normal"):
    ax.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.04", fc=fc, ec=ec)
    )
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=size,
        color=INK,
        weight=weight,
    )


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=14, color="#777777", lw=1.3
        )
    )


def pipeline(ax):
    ax.set_xlim(-0.1, 10.6)
    ax.set_ylim(0.15, 1.65)
    ax.axis("off")
    items = [
        (0.0, 1.55, "residual de\nMedGemma, x\n(2,560 números)"),
        (1.9, 1.2, "encoder\nW_enc · x + b"),
        (3.45, 1.75, "regla de activación\n(lo que cambia entre\narquitecturas)"),
        (5.55, 1.65, "latentes dispersos\n16,384; solo ~L0\ndistintos de cero"),
        (7.55, 1.1, "decoder\nW_dec"),
        (9.0, 1.5, "reconstrucción\nx̂ ≈ x"),
    ]
    for i, (x, w, t) in enumerate(items):
        fc = "#fff4d6" if i == 2 else "#f4f4f4"
        box(ax, x, 0.25, w, 1.1, t, fc=fc, size=9.5, weight="bold" if i == 2 else "normal")
        if i:
            px, pw, _ = items[i - 1]
            arrow(ax, px + pw + 0.03, 0.8, x - 0.03, 0.8)
    ax.text(
        5.25,
        1.55,
        "Todas las SAEs: misma forma; solo cambia cómo se eligen los latentes activos",
        ha="center",
        fontsize=11.5,
        weight="bold",
        color=INK,
    )


def bars(ax, vals, keep, color, title, sub):
    ax.bar(range(N), np.clip(vals, 0, None), color=[color if k else GRAY for k in keep], width=0.75)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_title(title, fontsize=11.5, weight="bold", color=color, loc="left")
    ax.text(0, -0.2, sub, transform=ax.transAxes, fontsize=9, color=INK, va="top", wrap=True)


def main() -> None:
    fig = plt.figure(figsize=(13, 9.2))
    gs = fig.add_gridspec(3, 2, height_ratios=[0.4, 1, 1.15], hspace=0.8, wspace=0.18)
    pipeline(fig.add_subplot(gs[0, :]))

    pre = rng.gamma(1.6, 1.0, N)

    # TopK: the k largest of each token
    ax = fig.add_subplot(gs[1, 0])
    k = 4
    keep = np.zeros(N, bool)
    keep[np.argsort(pre)[-k:]] = True
    bars(
        ax,
        pre,
        keep,
        COLOR["TopK"],
        "TopK",
        f"Cada token conserva sus k latentes más altos (aquí k = {k}).\n"
        "L0 exacto en cada token; los demás se ponen en cero.",
    )
    ax.set_ylabel("un token", fontsize=9)

    # BatchTopK: the k·B largest of the whole batch
    ax = fig.add_subplot(gs[1, 1])
    B = 4
    mat = rng.gamma(1.4, 1.0, (B, N)) * rng.uniform(0.6, 1.6, (B, 1))
    thr = np.sort(mat.ravel())[-k * B]
    on = mat >= thr
    img = np.where(on, 1.0, 0.0)
    ax.imshow(
        img,
        cmap=plt.matplotlib.colors.ListedColormap(["#f0f0f0", COLOR["BatchTopK"]]),
        aspect="auto",
    )
    for b in range(B):
        ax.text(N - 0.3, b, f"  L0 = {on[b].sum()}", va="center", fontsize=8.5, color=INK)
    ax.set_xlim(-0.5, N + 2.2)
    ax.set_yticks(range(B), [f"token {b + 1}" for b in range(B)], fontsize=8.5)
    ax.set_xticks([])
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.set_title("BatchTopK", fontsize=11.5, weight="bold", color=COLOR["BatchTopK"], loc="left")
    ax.text(
        0,
        -0.2,
        f"Los k·B más altos de todo el lote ({k}×{B} = {k * B}): L0 promedio k, pero\n"
        "unos tokens usan más latentes y otros menos. En uso, un umbral fijo.",
        transform=ax.transAxes,
        fontsize=9,
        color=INK,
        va="top",
    )

    # JumpReLU: a learned threshold per latent
    ax = fig.add_subplot(gs[2, 0])
    theta = rng.uniform(0.6, 2.6, N)
    keep = pre > theta
    bars(
        ax,
        pre,
        keep,
        COLOR["JumpReLU"],
        "JumpReLU  (también Gemma Scope 2)",
        "Cada latente tiene su propio umbral θ aprendido (rayas negras):\n"
        "se activa solo si lo supera. L0 se controla con una penalización.",
    )
    for i, t in enumerate(theta):
        ax.plot([i - 0.42, i + 0.42], [t, t], color="k", lw=1.6)

    # Matryoshka: nested prefixes, each must reconstruct
    ax = fig.add_subplot(gs[2, 1])
    keep = np.zeros(N, bool)
    keep[np.argsort(pre)[-k:]] = True
    ax.bar(
        range(N),
        np.clip(pre, 0, None),
        color=[COLOR["Matryoshka"] if c else GRAY for c in keep],
        width=0.75,
    )
    top = pre.max() * 1.05
    for j, (m, lab) in enumerate([(1, "1,024"), (4, "4,096"), (16, "16,384")]):
        y = -0.55 - 0.65 * j
        ax.plot(
            [-0.4, m - 0.6],
            [y, y],
            color=COLOR["Matryoshka"],
            lw=3,
            clip_on=False,
            solid_capstyle="butt",
        )
        ax.text(16.0, y, f"primeros {lab}", va="center", fontsize=8.5, color=INK)
    ax.text(
        16.0,
        -0.05,
        "cada prefijo debe\nreconstruir x:",
        va="bottom",
        fontsize=8.5,
        color=INK,
        style="italic",
    )
    ax.set_xlim(-0.6, 21.5)
    ax.set_ylim(-2.0, top)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.axhline(0, color="#888888", lw=0.8)
    ax.set_title("Matryoshka", fontsize=11.5, weight="bold", color=COLOR["Matryoshka"], loc="left")
    ax.text(
        0,
        -0.2,
        "Misma regla que BatchTopK, pero la pérdida suma la reconstrucción con\n"
        "prefijos anidados: los primeros latentes aprenden lo general.",
        transform=ax.transAxes,
        fontsize=9,
        color=INK,
        va="top",
    )

    fig.text(
        0.5,
        0.005,
        "Dibujo con 16 latentes de juguete; las SAEs reales tienen 16,384 "
        "y se comparan con el mismo L0 (32, 64, 128) y los mismos 10 M de tokens.",
        ha="center",
        fontsize=9,
        color="#666666",
    )
    out = Path(__file__).with_name("figs") / "arquitecturas.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
