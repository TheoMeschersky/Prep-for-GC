"""«Исключительно русские» эмоции (пайплайн v3, раздел 9): векторы и их место в основной геометрии.

Основное пространство (131 эмоция) не перестраивается:
  вектор нового слова = его среднее по историям − grand mean ТОЛЬКО основных 131 эмоций,
  затем та же очистка нейтральными диалогами (project_out_top_pcs, 50% дисперсии)
  по neutral.pt основного RU-запуска.
Для 131 основной эмоции та же процедура в точности воспроизводит compute_emotion_vectors
(проверяется в `extra_vectors`).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .analysis_lib import POS, NEG, HI, LO, cos

VARIANCE_TARGET = 0.50


def _load_means(act_dir: Path, keys: list[str], story_filter=None) -> torch.Tensor:
    """Средние активации по историям эмоции: (n_keys, n_layers, d_model).

    story_filter(story_index) -> bool оставляет часть историй (для половин тем)."""
    out = []
    for k in keys:
        b = torch.load(act_dir / f"{k}__canonical.pt", weights_only=False)
        a = b["activations"].float()
        if story_filter is not None:
            keep = [j for j, i in enumerate(b["story_indices"]) if story_filter(i)]
            a = a[keep]
        out.append(a.mean(0))
    return torch.stack(out)


def extra_vectors(run_dir: Path, main_ids: list[str], extra_keys: list[str],
                  extra_subdir: str = "activations_ru_only",
                  main_filter=None, extra_filter=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Векторы основных и новых эмоций по правилу раздела 9 (все слои, после очистки)."""
    from emotion_probes.probes import project_out_top_pcs

    data = run_dir / "data"
    main = _load_means(data / "activations", main_ids, main_filter)
    extra = _load_means(data / extra_subdir, extra_keys, extra_filter)
    grand = main.mean(0, keepdim=True)
    neutral = torch.load(data / "activations" / "neutral.pt", weights_only=False)
    both = torch.cat([main - grand, extra - grand])
    cleaned = project_out_top_pcs(both, neutral, VARIANCE_TARGET)
    return cleaned[: len(main_ids)], cleaned[len(main_ids):]


def pca_project(E: list[str], V: np.ndarray, X: np.ndarray, n: int = 10):
    """PCA основного набора (как analysis_lib.pca_fit, те же якоря знаков) и проекция X на неё."""
    from sklearn.decomposition import PCA

    mu = V.mean(0)
    p = PCA(n).fit(V - mu)
    Z = p.transform(V - mu)
    Zx = p.transform(X - mu) if len(X) else np.zeros((0, n))
    ix = lambda L: [E.index(e) for e in L if e in E]
    for k, (a, b) in enumerate([(POS, NEG), (HI, LO)]):
        if Z[ix(a), k].mean() < Z[ix(b), k].mean():
            Z[:, k] *= -1
            Zx[:, k] *= -1
    return p, Z, Zx


def residual_share(p, V_mu: np.ndarray, x: np.ndarray, k: int) -> float:
    """Доля квадрата нормы (x − mu) вне подпространства первых k PC."""
    xc = x - V_mu
    proj = p.components_[:k].T @ (p.components_[:k] @ xc)
    return float(((xc - proj) ** 2).sum() / (xc ** 2).sum())


def describe(E: list[str], V: np.ndarray, keys: list[str], X: np.ndarray,
             labels: dict[str, str], n_neighbors: int = 10) -> dict:
    """Положение новых слов: PC1–3, соседи по косинусу, доля нормы вне топ-3/топ-10 PC
    (с базой: та же доля для каждой основной эмоции при PCA без неё, leave-one-out)."""
    from sklearn.decomposition import PCA

    p, Z, Zx = pca_project(E, V, X)
    mu = V.mean(0)
    Vn = V / np.linalg.norm(V, axis=1, keepdims=True)
    # база для доли нормы вне PC: каждая основная эмоция, исключённая из PCA
    loo = {3: [], 10: []}
    for i in range(len(E)):
        Vi = np.delete(V, i, axis=0)
        pi = PCA(10).fit(Vi - Vi.mean(0))
        for k in loo:
            loo[k].append(residual_share(pi, Vi.mean(0), V[i], k))
    C = Vn @ Vn.T
    np.fill_diagonal(C, -1)
    out = {"baseline_outside_pcs_median": {f"top{k}": round(float(np.median(v)), 3) for k, v in loo.items()},
           "baseline_max_cos_median": round(float(np.median(C.max(1))), 3),
           "words": {}}
    for j, key in enumerate(keys):
        c = Vn @ (X[j] / np.linalg.norm(X[j]))
        nn = np.argsort(-c)[:n_neighbors]
        d = {"ru": labels.get(key, key),
             "pc1_valence": round(float(Zx[j, 0]), 3), "pc2_arousal": round(float(Zx[j, 1]), 3),
             "pc3": round(float(Zx[j, 2]), 3),
             "pc1_percentile": round(float((Z[:, 0] < Zx[j, 0]).mean() * 100), 1),
             "pc2_percentile": round(float((Z[:, 1] < Zx[j, 1]).mean() * 100), 1),
             "neighbors": [{"emotion": E[i], "ru": labels.get(E[i], E[i]), "cos": round(float(c[i]), 3)}
                           for i in nn],
             "max_cos": round(float(c[nn[0]]), 3),
             "norm_ratio_to_median": round(float(np.linalg.norm(X[j]) / np.median(np.linalg.norm(V, axis=1))), 3)}
        for k in loo:
            s = residual_share(p, mu, X[j], k)
            d[f"outside_top{k}"] = round(s, 3)
            d[f"outside_top{k}_percentile"] = round(float((np.array(loo[k]) < s).mean() * 100), 1)
        out["words"][key] = d
    return out


def stability(E: list[str], V: np.ndarray, X: np.ndarray) -> dict:
    """Не поворачивают ли новые слова оси: PCA на 131+новые против PCA на 131 (координаты 131
    основных эмоций, PC1–3, Procrustes; 0 = совпадение) и угол между PC1 / PC2 двух разложений."""
    from scipy.spatial import procrustes

    _, Z, _ = pca_project(E, V, X)
    E2 = E + [f"__x{j}" for j in range(len(X))]
    _, Z2, _ = pca_project(E2, np.vstack([V, X]), X)
    disp = procrustes(Z[:, :3], Z2[: len(E), :3])[2]
    r = [abs(float(np.corrcoef(Z[:, k], Z2[: len(E), k])[0, 1])) for k in range(3)]
    return {"procrustes_pc1_3": round(float(disp), 4), "abs_r_pc1": round(r[0], 4),
            "abs_r_pc2": round(r[1], 4), "abs_r_pc3": round(r[2], 4)}


def split_half(run_dir: Path, main_ids: list[str], extra_keys: list[str], layer: int,
               stories_main: list[dict], stories_extra: list[dict], half: set[str]):
    """Векторы по половине тем (для надёжности: косинус вектора эмоции между половинами)."""
    f_main = lambda i: stories_main[i]["topic"] in half
    f_extra = lambda i: stories_extra[i]["topic"] in half
    m, x = extra_vectors(run_dir, main_ids, extra_keys, main_filter=f_main, extra_filter=f_extra)
    return m[:, layer].numpy(), x[:, layer].numpy()


def reliability(run_dir: Path, main_ids: list[str], extra_keys: list[str], layer: int,
                corpora: Path) -> dict:
    """Косинус вектора эмоции между половинами тем H1/H2 (как в потолке шума):
    для новых слов и распределение для основных."""
    read = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    sm, sx = read(corpora / "ru/stories.jsonl"), read(corpora / "ru_only/stories.jsonl")
    topics = sorted({s["topic"] for s in read(corpora / "en/stories.jsonl")})
    H1, H2 = set(topics[:5]), set(topics[5:])
    m1, x1 = split_half(run_dir, main_ids, extra_keys, layer, sm, sx, H1)
    m2, x2 = split_half(run_dir, main_ids, extra_keys, layer, sm, sx, H2)
    rowcos = lambda a, b: (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
    cm, cx = rowcos(m1, m2), rowcos(x1, x2)
    return {"main_median": round(float(np.median(cm)), 3),
            "main_p10_p90": [round(float(np.percentile(cm, 10)), 3), round(float(np.percentile(cm, 90)), 3)],
            "words": {k: {"cos_halves": round(float(c), 3),
                          "percentile_among_main": round(float((cm < c).mean() * 100), 1)}
                      for k, c in zip(extra_keys, cx)}}
