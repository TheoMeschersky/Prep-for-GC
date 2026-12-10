"""Рисунки одного запуска с выравниванием порядка и выделением новых («исключительно русских») эмоций.

Параметры рисования те же, что в analysis_lib.figures (Холлоуэлл: average linkage по косинусу,
k-means k=10, UMAP n_neighbors=15, min_dist=0.1, cosine, seed 42), но:
  * косинусная матрица строится в ЕДИНОМ порядке эмоций — порядке кластеризации EN-запуска;
    RU-матрица использует тот же порядок, поэтому две схемы сравниваются клетка в клетку;
  * новые эмоции (если есть) дописываются в конец матрицы за разделительной линией и
    выделяются красным на всех рисунках (PCA: проекция на оси основного набора).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.cluster.hierarchy import leaves_list, linkage  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402

from .analysis_lib import RM, cos  # noqa: E402
from .extra import pca_project  # noqa: E402

HL = "#d62728"  # цвет новых эмоций


def linkage_order(E: list[str], V: np.ndarray) -> list[str]:
    """Порядок эмоций по average linkage (косинус), как в analysis_lib.figures."""
    return [E[i] for i in leaves_list(linkage(V, "average", metric="cosine"))]


def cosine_aligned(E, V, order, title, path, labels=None, extra=None):
    """Косинусная матрица в заданном порядке `order`; extra = (keys, X) дописываются в конец."""
    lab = labels or {}
    idx = [E.index(e) for e in order if e in E]
    M = V[idx]
    names = [lab.get(E[i], E[i]) for i in idx]
    n_main = len(idx)
    if extra is not None:
        keys, X = extra
        M = np.vstack([M, X])
        names += [lab.get(k, k) for k in keys]
    C = cos(M)
    n = len(names)
    fig, ax = plt.subplots(figsize=(16, 16))
    im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(n)); ax.set_xticklabels(names, rotation=90, fontsize=5)
    ax.set_yticks(range(n)); ax.set_yticklabels(names, fontsize=5)
    if n > n_main:
        for t in ax.get_xticklabels()[n_main:] + ax.get_yticklabels()[n_main:]:
            t.set_color(HL); t.set_fontweight("bold"); t.set_fontsize(7)
        for f in (ax.axhline, ax.axvline):
            f(n_main - 0.5, color="black", lw=1.2)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    ax.set_title(title)
    plt.savefig(path, dpi=200, bbox_inches="tight"); plt.close()


def _mark_extra(ax, P, keys, labels):
    ax.scatter(P[:, 0], P[:, 1], marker="*", s=420, c=HL, edgecolors="black", linewidths=0.8, zorder=5)
    for (x, y), k in zip(P, keys):
        ax.annotate(labels.get(k, k), (x, y), xytext=(7, 7), textcoords="offset points", fontsize=11,
                    fontweight="bold", color=HL, zorder=6,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=HL, lw=0.8, alpha=0.9))


def pca_umap_rm(E, V, title, out, labels=None, extra=None):
    """PCA, UMAP и сравнение с Расселом–Мехрабианом. Новые эмоции: красные звёзды."""
    lab = labels or {}
    names = [lab.get(e, e) for e in E]
    X = extra[1] if extra is not None else np.zeros((0, V.shape[1]))
    keys = extra[0] if extra is not None else []
    p, Z, Zx = pca_project(E, V, X)
    km = KMeans(10, n_init=10, random_state=0).fit_predict(V)

    fig, ax = plt.subplots(figsize=(12, 10))
    ax.scatter(Z[:, 0], Z[:, 1], c=km, cmap="tab10", s=15)
    for i, t in enumerate(names):
        ax.annotate(t, Z[i, :2], fontsize=6)
    if len(keys):
        _mark_extra(ax, Zx[:, :2], keys, lab)
    ax.axhline(0, c="grey", lw=.5); ax.axvline(0, c="grey", lw=.5)
    ax.set_xlabel(f"PC1 (valence) {p.explained_variance_ratio_[0]:.1%}")
    ax.set_ylabel(f"PC2 (arousal) {p.explained_variance_ratio_[1]:.1%}")
    ax.set_title(title + ": PCA" + (" (новые слова спроецированы на оси 131 эмоции)" if len(keys) else ""))
    plt.savefig(f"{out}_pca.png", dpi=200, bbox_inches="tight"); plt.close()

    import umap
    U = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=42).fit_transform(np.vstack([V, X]))
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.scatter(U[: len(E), 0], U[: len(E), 1], c=km, cmap="tab10", s=15)
    for i, t in enumerate(names):
        ax.annotate(t, U[i], fontsize=6)
    if len(keys):
        _mark_extra(ax, U[len(E):], keys, lab)
    ax.set_title(title + ": UMAP, k-means k=10")
    plt.savefig(f"{out}_umap.png", dpi=200, bbox_inches="tight"); plt.close()

    rm = pd.read_csv(RM); rm["t"] = rm.Term.str.lower().str.strip(); rm = rm[rm.t.isin(E)]
    i = [E.index(t) for t in rm.t]
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    axs[0].scatter(rm["Pleasure Mean"], Z[i, 0], s=15); axs[0].set_xlabel("Pleasure (R-M)"); axs[0].set_ylabel("PC1")
    axs[1].scatter(rm["Arousal Mean"], Z[i, 1], s=15); axs[1].set_xlabel("Arousal (R-M)"); axs[1].set_ylabel("PC2")
    for ax_, col, k in [(axs[0], "Pleasure Mean", 0), (axs[1], "Arousal Mean", 1)]:
        for t, xv, yv in zip(rm.t, rm[col], Z[i, k]):
            ax_.annotate(lab.get(t, t), (xv, yv), fontsize=6)
    fig.suptitle(title + ": оси PCA и оценки Рассела–Мехрабиана")
    plt.savefig(f"{out}_rm.png", dpi=200, bbox_inches="tight"); plt.close()
