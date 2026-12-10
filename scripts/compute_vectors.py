"""Векторы эмоций и анализ одного запуска (пайплайн v3, раздел 5.3; для Gemma — раздел 4, ячейка 4).

Для каждого run (например giga_en):
  runs/<run>/data/activations/*.pt  ->  compute_emotion_vectors (emotion_probes)  ->  runs/<run>/data/vectors/canonical.pt
  pca_summary на L17 (основной) и L18 (устойчивость), k компонент очистки на L17,
  рисунки results/<run>_{cosine,pca,umap,rm}.png, сводка results/<run>_summary.json.

Запуск:  .venv/bin/python scripts/compute_vectors.py giga_en giga_ru
         --no-recompute  — взять уже готовый canonical.pt (так проверяются запуски Gemma из Colab)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from emotion_ru.analysis_lib import figures, load_vectors, pca_summary  # noqa: E402

LAYER, LAYER_ROBUST = 17, 18
TITLES = {"gemma2b": "Gemma-2-2B", "giga": "GigaChat3-10B"}


def n_clean_pcs(neutral: torch.Tensor, layer: int, target: float = 0.50) -> int:
    """Сколько PC нейтральных диалогов вычитает очистка на слое (как project_out_top_pcs)."""
    X = neutral[:, layer].float()
    S = torch.linalg.svd(X - X.mean(0, keepdim=True), full_matrices=False).S
    r = (S**2) / (S**2).sum()
    return int((torch.cumsum(r, 0) >= target).nonzero()[0].item()) + 1


def process(run: str, recompute: bool) -> dict:
    from emotion_probes.config import Config
    from emotion_probes.probes import compute_emotion_vectors, save_vectors

    emos = pd.read_csv(REPO / "data/emotions.csv")
    ids = list(emos.id_en.str.strip())
    ru = dict(zip(ids, emos.ru.str.strip()))
    model, lang = run.rsplit("_", 1)
    cfg = Config(model_name=model, device="cpu", dtype="float32", emotion_subset=ids,
                 project_root=REPO / "runs" / run)
    vec_path = cfg.vectors_dir / "canonical.pt"
    neutral = torch.load(cfg.activations_dir / "neutral.pt", weights_only=False)

    if recompute or not vec_path.exists():
        n_files = len(list(cfg.activations_dir.glob("*__canonical.pt")))
        assert n_files == len(ids), f"{run}: {n_files} файлов активаций, ожидалось {len(ids)}"
        vec = compute_emotion_vectors(cfg.activations_dir, neutral, cfg)
        save_vectors(vec, cfg)

    E, V = load_vectors(vec_path, layer=LAYER)
    assert len(E) == len(ids), f"{run}: {len(E)} эмоций в векторах"
    s = pca_summary(E, V)
    s["layer"] = LAYER
    with open(REPO / f"data/corpora/{lang}/stories.jsonl", encoding="utf-8") as f:
        s["n_stories"] = sum(1 for line in f if line.strip())
    s["n_neutral"] = int(neutral.shape[0])
    s["k_clean_pcs_L17"] = n_clean_pcs(neutral, LAYER)
    E18, V18 = load_vectors(vec_path, layer=LAYER_ROBUST)
    s["L18"] = pca_summary(E18, V18)
    title = f"{TITLES.get(model, model)} {lang.upper()} L{LAYER}"
    figures(E, V, title, str(REPO / "results" / run), labels=ru if lang == "ru" else None)
    (REPO / "results" / f"{run}_summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=1))
    return s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="например giga_en giga_ru")
    ap.add_argument("--no-recompute", action="store_true")
    a = ap.parse_args()
    (REPO / "results").mkdir(exist_ok=True)
    for run in a.runs:
        s = process(run, recompute=not a.no_recompute)
        print(run, json.dumps(s, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
