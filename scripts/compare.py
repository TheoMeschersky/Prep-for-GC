"""Сравнения запусков (пайплайн v3, раздел 6) и итоговая таблица (раздел 8).

6.1  EN↔RU внутри модели (gemma2b, giga): RSA, Procrustes (PC1–3), cross-ARI; по эмоциям row_rho и
     nn_overlap -> results/<m>_en_vs_ru_per_emotion.csv (самые «сместившиеся» сверху).
6.2  Потолок шума: 10 тем делятся на две половины (по 5), векторы по половинам; RSA внутри языка
     (H1 vs H2) и между языками на разных половинах; normalized = cross / sqrt(within_EN · within_RU).
     Межмодельное сравнение: Gemma EN↔Giga EN, Gemma RU↔Giga RU (полные векторы + та же нормировка).
Итог: results/comparisons.json и results/report.md.

Запуск: .venv/bin/python scripts/compare.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from emotion_ru.analysis_lib import compare, load_vectors  # noqa: E402
from emotion_probes.probes import project_out_top_pcs  # noqa: E402

L = 17
MODELS = ["gemma2b", "giga"]
SUSPECT = ["enthusiastic", "grief-stricken", "relieved"]  # сомнительные переводы (раздел 1.5)
emos = pd.read_csv(REPO / "data/emotions.csv")
IDS = list(emos.id_en.str.strip())
RU = dict(zip(IDS, emos.ru.str.strip()))


def vec(run: str):
    return load_vectors(REPO / f"runs/{run}/data/vectors/canonical.pt", L)


def stories(lang: str) -> list[dict]:
    with open(REPO / f"data/corpora/{lang}/stories.jsonl", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def half_vectors(run: str, lang: str, topics_half: set[str]) -> np.ndarray:
    """Копия half_vectors из раздела 6.2 пайплайна."""
    S = stories(lang)
    act = REPO / f"runs/{run}/data/activations"
    means = []
    for e in IDS:
        b = torch.load(act / f"{e}__canonical.pt", weights_only=False)
        keep = [k for k, i in enumerate(b["story_indices"]) if S[i]["topic"] in topics_half]
        means.append(b["activations"][keep, L].mean(0))
    M = torch.stack(means)
    M = (M - M.mean(0))[:, None, :]
    neu = torch.load(act / "neutral.pt", weights_only=False)[:, L:L + 1]
    return project_out_top_pcs(M, neu, 0.50)[:, 0].numpy()


def rsa(a, b) -> float:
    return compare(IDS, a, IDS, b)[0]["RSA"]


def main() -> int:
    out: dict = {"layer": L, "en_vs_ru": {}, "noise_ceiling": {}, "cross_model": {}}

    # 6.1 EN↔RU
    for m in MODELS:
        Ee, Ve = vec(f"{m}_en"); Er, Vr = vec(f"{m}_ru")
        summ, per = compare(Ee, Ve, Er, Vr)
        per.insert(1, "ru", per.emotion.map(RU))
        per["rank_from_worst"] = range(1, len(per) + 1)
        per.to_csv(REPO / f"results/{m}_en_vs_ru_per_emotion.csv", index=False)
        summ["top15_shifted"] = per.head(15)[["emotion", "ru", "row_rho", "nn_overlap"]].round(3).to_dict("records")
        summ["suspect_translations"] = per[per.emotion.isin(SUSPECT)][
            ["emotion", "ru", "row_rho", "nn_overlap", "rank_from_worst"]].round(3).to_dict("records")
        out["en_vs_ru"][m] = summ
        print(m, "EN vs RU", {k: v for k, v in summ.items() if k in ("n", "RSA", "procrustes_disparity", "cross_ARI")})
        print(per.head(15)[["emotion", "ru", "row_rho", "nn_overlap"]].to_string(index=False))

    # 6.2 потолок шума (половины тем, по 10 историй на эмоцию)
    T = sorted({s["topic"] for s in stories("en")})
    H1, H2 = set(T[:5]), set(T[5:])
    halves = {}
    for m in MODELS:
        for lang in ["en", "ru"]:
            halves[(m, lang)] = (half_vectors(f"{m}_{lang}", lang, H1), half_vectors(f"{m}_{lang}", lang, H2))
        (en1, en2), (ru1, ru2) = halves[(m, "en")], halves[(m, "ru")]
        w_en, w_ru = rsa(en1, en2), rsa(ru1, ru2)
        x = (rsa(en1, ru2) + rsa(en2, ru1)) / 2
        out["noise_ceiling"][m] = dict(within_EN=w_en, within_RU=w_ru, cross=round(x, 3),
                                       normalized=round(x / np.sqrt(w_en * w_ru), 3))
        print(m, "noise ceiling", out["noise_ceiling"][m])

    # Межмодельное: Gemma ↔ GigaChat в одном языке
    for lang in ["en", "ru"]:
        Eg, Vg = vec(f"gemma2b_{lang}"); Ec, Vc = vec(f"giga_{lang}")
        summ, per = compare(Eg, Vg, Ec, Vc)
        per.insert(1, "ru", per.emotion.map(RU))
        per.to_csv(REPO / f"results/gemma2b_vs_giga_{lang}_per_emotion.csv", index=False)
        (g1, g2), (c1, c2) = halves[("gemma2b", lang)], halves[("giga", lang)]
        w_g, w_c = rsa(g1, g2), rsa(c1, c2)
        x = (rsa(g1, c2) + rsa(g2, c1)) / 2
        summ.update(half_within_gemma=w_g, half_within_giga=w_c, half_cross=round(x, 3),
                    normalized=round(x / np.sqrt(w_g * w_c), 3))
        out["cross_model"][lang] = summ
        print("gemma2b vs giga", lang, summ)

    (REPO / "results/comparisons.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    write_report(out)
    return 0


def write_report(cmp: dict) -> None:
    rows = []
    for run in ["gemma2b_en", "gemma2b_ru", "giga_en", "giga_ru"]:
        s = json.loads((REPO / f"results/{run}_summary.json").read_text())
        pc = s["pc_var"]
        rows.append(f"| {run} | {s.get('n_stories', '')} | {s.get('k_clean_pcs_L17', '')} | "
                    f"{pc[0]:.2f} / {pc[1]:.2f} / {pc[2]:.2f} | {s['valence_r']:.3f} | {s['arousal_r']:.3f} | "
                    f"{s['self_ARI']:.3f} | {s.get('L18', {}).get('valence_r', '')} / {s.get('L18', {}).get('arousal_r', '')} |")
    pair = []
    for m in MODELS:
        e, n = cmp["en_vs_ru"][m], cmp["noise_ceiling"][m]
        pair.append(f"| {m} EN↔RU | {e['RSA']} | {n['normalized']} (within EN {n['within_EN']}, RU {n['within_RU']}, cross {n['cross']}) | "
                    f"{e['procrustes_disparity']} | {e['cross_ARI']} |")
    for lang in ["en", "ru"]:
        c = cmp["cross_model"][lang]
        pair.append(f"| Gemma↔Giga {lang.upper()} | {c['RSA']} | {c['normalized']} (within Gemma {c['half_within_gemma']}, Giga {c['half_within_giga']}, cross {c['half_cross']}) | "
                    f"{c['procrustes_disparity']} | {c['cross_ARI']} |")
    shifted = []
    for m in MODELS:
        shifted.append(f"\n**{m}**: " + ", ".join(f"{r['emotion']} ({r['ru']}) {r['row_rho']:.2f}"
                                                for r in cmp["en_vs_ru"][m]["top15_shifted"]))
        shifted.append(f"\nСомнительные переводы ({m}): " + "; ".join(
            f"{r['emotion']} → {r['ru']}: row_rho {r['row_rho']:.2f}, место {r['rank_from_worst']}/131 с конца"
            for r in cmp["en_vs_ru"][m]["suspect_translations"]))
    text = f"""# Итоги: векторы эмоций EN/RU, слой {L}

Генерируется `scripts/compare.py`. Интерпретация: [conclusions.md](conclusions.md). 131 эмоция, 20 историй на эмоцию (10 тем × 2), очистка 50% дисперсии нейтральных.

## Запуски

| run | историй | k очистки L17 | PC1 / PC2 / PC3 % | valence r | arousal r | self-ARI | L18 valence / arousal |
|---|---|---|---|---|---|---|---|
{chr(10).join(rows)}
| эталон автора: 2B base, 171 эмоция × 1200 | | | 31.62 / 12.75 / 11.52 | 0.711 | 0.499 | 0.717 | |

valence/arousal r: корреляция PC1/PC2 с оценками Рассела–Мехрабиана (38 слов). Для RU используются те же английские оценки,
пары сопоставлены по id_en.

## Пары

| пара | RSA | normalized RSA (потолок шума, половины тем) | Procrustes (PC1–3) | cross-ARI |
|---|---|---|---|---|
{chr(10).join(pair)}

normalized ≈ 1: геометрия совпадает в пределах шума; заметно меньше 1: различие реально.

## Самые «сместившиеся» эмоции EN↔RU (row_rho, топ-15)
{''.join(shifted)}

Подробно: `results/*_en_vs_ru_per_emotion.csv`, `results/gemma2b_vs_giga_*_per_emotion.csv`, `results/comparisons.json`.
"""
    (REPO / "results/report.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
