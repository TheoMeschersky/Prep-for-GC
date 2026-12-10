"""Проверка гипотезы RU ≥ EN, сравнение EN↔RU и итоговая таблица (пайплайн v3, разделы 6 и 8).

1. Выраженность геометрии в каждом языке (GigaChat, слой 17): доля PC1, корреляции PC1/PC2 с
   valence/arousal Рассела–Мехрабиана, self-ARI, надёжность (RSA между половинами тем).
   Bootstrap по историям (B=200: внутри каждой эмоции 20 историй с возвращением, очистка той же
   нейтральной базой) даёт 95% интервалы для valence r, arousal r и для разности RU − EN.
   Для доли PC1 bootstrap смещён вниз (повторы историй добавляют шум), поэтому PC1 сравнивается
   на двух половинах тем (по 10 историй на эмоцию в обоих языках).
2. EN↔RU: RSA, Procrustes (PC1–3), cross-ARI; по эмоциям row_rho и nn_overlap
   -> results/giga_en_vs_ru_per_emotion.csv (самые «сместившиеся» сверху).
   Потолок шума: 10 тем делятся на две половины (по 5); normalized = cross / sqrt(within_EN · within_RU).
3. «Исключительно русские» эмоции: таблица из results/giga_ru_only.json (его пишет compute_vectors.py).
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
from emotion_ru.analysis_lib import compare, load_vectors, pca_fit, rm_corr  # noqa: E402
from emotion_probes.probes import project_out_top_pcs  # noqa: E402

L = 17
B = 200
SUSPECT = ["enthusiastic", "grief-stricken", "relieved"]  # сомнительные переводы (раздел 1.5)
emos = pd.read_csv(REPO / "data/emotions.csv")
IDS = list(emos.id_en.str.strip())
RU = dict(zip(IDS, emos.ru.str.strip()))


def vec(lang: str):
    return load_vectors(REPO / f"runs/giga_{lang}/data/vectors/canonical.pt", L)


def stories(lang: str) -> list[dict]:
    with open(REPO / f"data/corpora/{lang}/stories.jsonl", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def half_vectors(lang: str, topics_half: set[str]) -> np.ndarray:
    """Копия half_vectors из раздела 6.2 пайплайна."""
    S = stories(lang)
    act = REPO / f"runs/giga_{lang}/data/activations"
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


def bootstrap(lang: str, seed: int = 0) -> pd.DataFrame:
    """Bootstrap по историям: PC1 %, valence r, arousal r на слое L (очистка как в probes.py)."""
    act = REPO / f"runs/giga_{lang}/data/activations"
    A = [torch.load(act / f"{e}__canonical.pt", weights_only=False)["activations"][:, L].float().numpy()
         for e in IDS]
    neu = torch.load(act / "neutral.pt", weights_only=False)[:, L].float().numpy()
    Xc = neu - neu.mean(0)
    _, S, Vh = np.linalg.svd(Xc, full_matrices=False)
    r = S**2 / (S**2).sum()
    k = int(np.argmax(np.cumsum(r) >= 0.50)) + 1
    Vk = Vh[:k].T
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(B):
        M = np.stack([a[rng.integers(0, len(a), len(a))].mean(0) for a in A])
        V = M - M.mean(0)
        V = V - (V @ Vk) @ Vk.T
        p, Z = pca_fit(IDS, V)
        _, rv, ra = rm_corr(IDS, Z)
        rows.append(dict(pc1=p.explained_variance_ratio_[0] * 100, valence_r=rv, arousal_r=ra))
    return pd.DataFrame(rows)


def ci(x) -> list[float]:
    """Перцентильный 95% интервал."""
    return [round(float(np.percentile(x, 2.5)), 3), round(float(np.percentile(x, 97.5)), 3)]


def main() -> int:
    out: dict = {"layer": L, "bootstrap_B": B}

    # 1. Гипотеза: выраженность геометрии RU против EN
    T = sorted({s["topic"] for s in stories("en")})
    H1, H2 = set(T[:5]), set(T[5:])
    halves = {lang: (half_vectors(lang, H1), half_vectors(lang, H2)) for lang in ["en", "ru"]}
    bs = {lang: bootstrap(lang) for lang in ["en", "ru"]}
    hyp = {}
    for lang in ["en", "ru"]:
        s = json.loads((REPO / f"results/giga_{lang}_summary.json").read_text())
        hyp[lang] = dict(pc1=s["pc_var"][0], valence_r=s["valence_r"], arousal_r=s["arousal_r"],
                         self_ARI=s["self_ARI"], split_half_RSA=rsa(*halves[lang]),
                         pc1_halves=[round(float(pca_fit(IDS, h)[0].explained_variance_ratio_[0] * 100), 2)
                                     for h in halves[lang]],
                         ci95={m: ci(bs[lang][m]) for m in ["valence_r", "arousal_r"]})
    hyp["ru_minus_en_ci95"] = {m: ci(bs["ru"][m].values - bs["en"][m].values)
                               for m in ["valence_r", "arousal_r"]}
    out["hypothesis"] = hyp
    print("hypothesis", json.dumps(hyp, ensure_ascii=False))

    # 2. EN↔RU
    Ee, Ve = vec("en"); Er, Vr = vec("ru")
    summ, per = compare(Ee, Ve, Er, Vr)
    per.insert(1, "ru", per.emotion.map(RU))
    per["rank_from_worst"] = range(1, len(per) + 1)
    per.to_csv(REPO / "results/giga_en_vs_ru_per_emotion.csv", index=False)
    summ["top15_shifted"] = per.head(15)[["emotion", "ru", "row_rho", "nn_overlap"]].round(3).to_dict("records")
    summ["suspect_translations"] = per[per.emotion.isin(SUSPECT)][
        ["emotion", "ru", "row_rho", "nn_overlap", "rank_from_worst"]].round(3).to_dict("records")
    (en1, en2), (ru1, ru2) = halves["en"], halves["ru"]
    w_en, w_ru = rsa(en1, en2), rsa(ru1, ru2)
    x = (rsa(en1, ru2) + rsa(en2, ru1)) / 2
    summ["noise_ceiling"] = dict(within_EN=w_en, within_RU=w_ru, cross=round(x, 3),
                                 normalized=round(x / np.sqrt(w_en * w_ru), 3))
    out["en_vs_ru"] = summ
    print("EN vs RU", {k: v for k, v in summ.items() if k not in ("top15_shifted", "suspect_translations")})

    (REPO / "results/comparisons.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    write_report(out)
    return 0


def write_report(cmp: dict) -> None:
    h, e = cmp["hypothesis"], cmp["en_vs_ru"]
    n = e["noise_ceiling"]
    d = h["ru_minus_en_ci95"]
    fmt = lambda v, c: f"{v:.3f} [{c[0]:.2f}; {c[1]:.2f}]"
    hrows = []
    ph = lambda lang: " / ".join(f"{v:.1f}" for v in h[lang]["pc1_halves"])
    hrows.append(f"| доля дисперсии PC1, % (весь корпус; половины тем) | {h['en']['pc1']:.1f} ({ph('en')}) | "
                 f"{h['ru']['pc1']:.1f} ({ph('ru')}) | {h['ru']['pc1'] - h['en']['pc1']:+.1f} |")
    for key, name, prec in [("valence_r", "valence r (PC1 ↔ Рассел–Мехрабиан)", 3),
                            ("arousal_r", "arousal r (PC2 ↔ Рассел–Мехрабиан)", 3)]:
        cell = lambda lang: (f"{h[lang][key]:.{prec}f} [{h[lang]['ci95'][key][0]:.{prec}f}; "
                             f"{h[lang]['ci95'][key][1]:.{prec}f}]")
        hrows.append(f"| {name} | {cell('en')} | {cell('ru')} | [{d[key][0]:.{prec}f}; {d[key][1]:.{prec}f}] |")
    hrows.append(f"| self-ARI (устойчивость k-means) | {h['en']['self_ARI']:.3f} | {h['ru']['self_ARI']:.3f} | — |")
    hrows.append(f"| надёжность: RSA половин тем | {h['en']['split_half_RSA']:.3f} | {h['ru']['split_half_RSA']:.3f} | — |")

    runs = []
    for lang in ["en", "ru"]:
        s = json.loads((REPO / f"results/giga_{lang}_summary.json").read_text())
        pc = s["pc_var"]
        runs.append(f"| giga_{lang} | {s['n_stories']} | {s['k_clean_pcs_L17']} | "
                    f"{pc[0]:.2f} / {pc[1]:.2f} / {pc[2]:.2f} | {s['valence_r']:.3f} | {s['arousal_r']:.3f} | "
                    f"{s['self_ARI']:.3f} | {s['L18']['valence_r']} / {s['L18']['arousal_r']} |")

    shifted = ", ".join(f"{r['emotion']} ({r['ru']}) {r['row_rho']:.2f}" for r in e["top15_shifted"])
    suspect = "; ".join(f"{r['emotion']} → {r['ru']}: row_rho {r['row_rho']:.2f}, место {r['rank_from_worst']}/131 с конца"
                        for r in e["suspect_translations"])

    ro_path = REPO / "results/giga_ru_only.json"
    ro_text = ""
    if ro_path.exists():
        ro = json.loads(ro_path.read_text())
        rows = []
        for k, w in ro["words"].items():
            nb = ", ".join(f"{x['ru']} {x['cos']:.2f}" for x in w["neighbors"][:6])
            sh = ro["split_half"]["words"][k]
            rows.append(f"| {w['ru']} | {w['pc1_valence']:+.2f} ({w['pc1_percentile']:.0f}) | "
                        f"{w['pc2_arousal']:+.2f} ({w['pc2_percentile']:.0f}) | {nb} | "
                        f"{w['outside_top10']:.2f} ({w['outside_top10_percentile']:.0f}) | "
                        f"{sh['cos_halves']:.2f} ({sh['percentile_among_main']:.0f}) |")
        st = ro["axes_stability"]
        ro_text = f"""
## «Исключительно русские» эмоции (раздел 9 пайплайна)

Вектор нового слова = среднее по его 20 историям − grand mean 131 основной эмоции, затем та же очистка.
Основное пространство не перестраивается; в скобках — перцентиль среди 131 основной эмоции.

| слово | PC1 valence (перц.) | PC2 arousal (перц.) | ближайшие по косинусу | доля нормы вне топ-10 PC (перц.) | косинус половин тем (перц.) |
|---|---|---|---|---|---|
{chr(10).join(rows)}

База: у основных эмоций медиана максимального косинуса с соседом {ro['baseline_max_cos_median']}, медиана доли нормы
вне топ-10 PC (PCA без самой эмоции) {ro['baseline_outside_pcs_median']['top10']}, медиана косинуса половин
{ro['split_half']['main_median']}. Устойчивость осей при добавлении слов: Procrustes PC1–3 = {st['procrustes_pc1_3']},
|r| координат PC1/PC2 = {st['abs_r_pc1']} / {st['abs_r_pc2']}.
"""

    text = f"""# Итоги: GigaChat3-10B-A1.8B-base, EN и RU, слой {L}

Генерируется `scripts/compare.py`. Интерпретация: [conclusions.md](conclusions.md).
131 эмоция, 20 историй на эмоцию (10 тем × 2), очистка 50% дисперсии нейтральных диалогов.

## Гипотеза: геометрия в русском выражена не слабее, чем в английском

В квадратных скобках 95% bootstrap-интервал (B = {cmp['bootstrap_B']}, истории внутри эмоции с возвращением;
по 38 словам Рассела–Мехрабиана интервал был бы ещё шире). Для PC1 в скобках значения на двух половинах тем
(по 10 историй на эмоцию).

| мера | EN | RU | RU − EN |
|---|---|---|---|
{chr(10).join(hrows)}

## Запуски

| run | историй | k очистки L17 | PC1 / PC2 / PC3 % | valence r | arousal r | self-ARI | L18 valence / arousal |
|---|---|---|---|---|---|---|---|
{chr(10).join(runs)}

valence/arousal r: корреляция PC1/PC2 с оценками Рассела–Мехрабиана (38 слов). Для RU те же английские оценки,
пары сопоставлены по id_en.

## EN ↔ RU

| RSA | normalized RSA (потолок шума) | надёжность EN / RU | Procrustes (PC1–3) | cross-ARI |
|---|---|---|---|---|
| {e['RSA']} | {n['normalized']} | {n['within_EN']} / {n['within_RU']} (cross {n['cross']}) | {e['procrustes_disparity']} | {e['cross_ARI']} |

normalized ≈ 1: геометрия совпадает в пределах шума; заметно меньше 1: различие реально.

Самые «сместившиеся» эмоции (row_rho, топ-15): {shifted}.

Сомнительные переводы: {suspect}.
{ro_text}
Подробно: `results/giga_en_vs_ru_per_emotion.csv`, `results/comparisons.json`, `results/giga_ru_only.json`.
"""
    (REPO / "results/report.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
