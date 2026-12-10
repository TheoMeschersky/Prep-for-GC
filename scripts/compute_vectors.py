"""Векторы эмоций, сводки и рисунки запусков GigaChat (пайплайн v3, разделы 5.3 и 9).

  runs/giga_<lang>/data/activations/*.pt -> compute_emotion_vectors (emotion_probes)
                                         -> runs/giga_<lang>/data/vectors/canonical.pt
  pca_summary на L17 (основной) и L18 (устойчивость), число PC очистки на L17
  -> results/giga_<lang>_summary.json

Рисунки results/giga_<lang>_{cosine,pca,umap,rm}.png. Косинусные матрицы обоих языков
построены в одном порядке эмоций (кластеризация EN-запуска), поэтому сравниваются клетка в клетку.

«Исключительно русские» эмоции (data/ru_only_emotions.csv, активации в
runs/giga_ru/data/activations_ru_only/): векторы по правилу раздела 9 (src/emotion_ru/extra.py),
положение в геометрии -> results/giga_ru_only.json; на RU-рисунках они выделены красным.

Запуск:  .venv/bin/python scripts/compute_vectors.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from emotion_ru import extra as X  # noqa: E402
from emotion_ru.analysis_lib import load_vectors, pca_summary  # noqa: E402
from emotion_ru.plots import cosine_aligned, linkage_order, pca_umap_rm  # noqa: E402

LAYER, LAYER_ROBUST = 17, 18
MODEL = "ai-sage/GigaChat3-10B-A1.8B-base"
TITLE = "GigaChat3-10B"
RESULTS = REPO / "results"

emos = pd.read_csv(REPO / "data/emotions.csv")
IDS = list(emos.id_en.str.strip())
RU = dict(zip(IDS, emos.ru.str.strip()))
extra_csv = pd.read_csv(REPO / "data/ru_only_emotions.csv")
EXTRA_KEYS = list(extra_csv.key)
RU.update(dict(zip(extra_csv.key, extra_csv.ru)))


def n_clean_pcs(neutral: torch.Tensor, layer: int, target: float = 0.50) -> int:
    """Сколько PC нейтральных диалогов вычитает очистка на слое (как project_out_top_pcs)."""
    Xn = neutral[:, layer].float()
    S = torch.linalg.svd(Xn - Xn.mean(0, keepdim=True), full_matrices=False).S
    r = (S**2) / (S**2).sum()
    return int((torch.cumsum(r, 0) >= target).nonzero()[0].item()) + 1


def vectors(lang: str) -> Path:
    """compute_emotion_vectors из emotion_probes (без изменений) для 131 основной эмоции."""
    from emotion_probes.config import Config
    from emotion_probes.probes import compute_emotion_vectors, save_vectors

    cfg = Config(model_name=MODEL, device="cpu", dtype="float32", emotion_subset=IDS,
                 project_root=REPO / "runs" / f"giga_{lang}")
    n_files = sum((cfg.activations_dir / f"{e}__canonical.pt").exists() for e in IDS)
    assert n_files == len(IDS), f"giga_{lang}: {n_files} файлов активаций из {len(IDS)}"
    neutral = torch.load(cfg.activations_dir / "neutral.pt", weights_only=False)
    save_vectors(compute_emotion_vectors(cfg.activations_dir, neutral, cfg), cfg)
    return cfg.vectors_dir / "canonical.pt"


def summary(lang: str, vec_path: Path) -> dict:
    E, V = load_vectors(vec_path, layer=LAYER)
    assert len(E) == len(IDS)
    s = pca_summary(E, V)
    s["layer"] = LAYER
    with open(REPO / f"data/corpora/{lang}/stories.jsonl", encoding="utf-8") as f:
        s["n_stories"] = sum(1 for line in f if line.strip())
    neutral = torch.load(REPO / f"runs/giga_{lang}/data/activations/neutral.pt", weights_only=False)
    s["n_neutral"] = int(neutral.shape[0])
    s["k_clean_pcs_L17"] = n_clean_pcs(neutral, LAYER)
    s["L18"] = pca_summary(*load_vectors(vec_path, layer=LAYER_ROBUST))
    (RESULTS / f"giga_{lang}_summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=1))
    return s


def ru_only() -> tuple[list[str], "np.ndarray"] | None:
    """Векторы «исключительно русских» эмоций на L17 и их описание -> results/giga_ru_only.json."""
    run = REPO / "runs/giga_ru"
    if not all((run / "data/activations_ru_only" / f"{k}__canonical.pt").exists() for k in EXTRA_KEYS):
        print("нет активаций activations_ru_only: новые эмоции пропущены")
        return None
    main, extra = X.extra_vectors(run, IDS, EXTRA_KEYS)
    torch.save({"emotions": EXTRA_KEYS, "vectors": extra, "rule": "mean - grand_mean(131 main), "
                "then project_out_top_pcs(neutral RU, 0.5)"}, run / "data/vectors/ru_only.pt")
    E, V = load_vectors(run / "data/vectors/canonical.pt", LAYER)
    order = [IDS.index(e) for e in E]
    assert float((main[order, LAYER].numpy() - V).__abs__().max()) < 1e-5, "правило раздела 9 ≠ canonical.pt"
    Xl = extra[:, LAYER].numpy()
    out = {"layer": LAYER, "n_stories": {k: 20 for k in EXTRA_KEYS},
           **X.describe(E, V, EXTRA_KEYS, Xl, RU),
           "axes_stability": X.stability(E, V, Xl),
           "split_half": X.reliability(run, IDS, EXTRA_KEYS, LAYER, REPO / "data/corpora")}
    (RESULTS / "giga_ru_only.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return EXTRA_KEYS, Xl


def main() -> int:
    RESULTS.mkdir(exist_ok=True)
    paths = {lang: vectors(lang) for lang in ["en", "ru"]}
    for lang, p in paths.items():
        print(lang, json.dumps(summary(lang, p), ensure_ascii=False))
    extra = ru_only()

    En, Ven = load_vectors(paths["en"], LAYER)
    order = linkage_order(En, Ven)  # единый порядок для обеих матриц
    (RESULTS / "cosine_order.json").write_text(json.dumps(order, indent=0))
    for lang in ["en", "ru"]:
        E, V = load_vectors(paths[lang], LAYER)
        lab = RU if lang == "ru" else None
        ex = extra if lang == "ru" else None
        name = f"{TITLE} {lang.upper()} L{LAYER}"
        cosine_aligned(E, V, order, f"{name}: cosine (порядок эмоций EN-запуска"
                       + ("; новые слова в конце" if ex else "") + ")",
                       RESULTS / f"giga_{lang}_cosine.png", labels=lab, extra=ex)
        pca_umap_rm(E, V, name, str(RESULTS / f"giga_{lang}"), labels=lab, extra=ex)
    return 0


if __name__ == "__main__":
    sys.exit(main())
