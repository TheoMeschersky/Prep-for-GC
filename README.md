# Векторы эмоций в английском и русском: Gemma-2-2B и GigaChat3-10B

Повторение методики Anthropic «Emotion Concepts and their Function in a Large Language Model» в варианте
Холлоуэлла (базовые модели, код [emotion_probes](https://github.com/adamhollowell/emotion_probes)) на двух
языках. Пошаговый план: [docs/pipeline_v3_emotion_vectors_EN_RU.pdf](docs/pipeline_v3_emotion_vectors_EN_RU.pdf).

| Запуск | Модель | Корпус | Где считали |
|---|---|---|---|
| A | Gemma-2-2B (base) | EN | Colab T4 |
| B | Gemma-2-2B (base) | RU | Colab T4 |
| C | GigaChat3-10B-A1.8B-base | EN | vast.ai, L40S 46 ГБ |
| D | GigaChat3-10B-A1.8B-base | RU | vast.ai, L40S 46 ГБ |

**Итоги: [results/report.md](results/report.md), выводы: [results/conclusions.md](results/conclusions.md).**

## Что где лежит

```
data/                emotions.csv (131 пара id_en,ru), topics.json, corpora/{en,ru}/ (истории и нейтральные диалоги)
runs/<model>_<lang>/ активации и векторы (.pt, в git не хранятся)
results/             рисунки, сводки *_summary.json, таблицы сравнений, report.md
src/emotion_ru/      extract_hf.py (извлечение активаций GigaChat), smoke_test.py, analysis_lib.py
scripts/             fetch_drive.py, compute_vectors.py, compare.py, remote/ (работа с GPU-сервером)
docs/                пайплайн, статьи, colab/ (исходники из Colab)
CLAUDE.md            инструкции для Claude Code: правила метода, команды, где что считается
```

## Как воспроизвести

```bash
# окружение (CPU достаточно для анализа)
conda create -p ./.venv python=3.12
git clone https://github.com/adamhollowell/emotion_probes external/emotion_probes
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
.venv/bin/pip install -e external/emotion_probes pandas scikit-learn scipy matplotlib umap-learn

.venv/bin/python scripts/fetch_drive.py            # активации Gemma (запуски A и B) с Google Drive

# GigaChat на GPU-сервере (нужно ≥40 ГБ видеопамяти; transformers<5)
bash scripts/remote/push.sh && bash scripts/remote/run_extract.sh
bash scripts/remote/status.sh                      # прогресс
bash scripts/remote/pull.sh                        # забрать активации

.venv/bin/python scripts/compute_vectors.py giga_en giga_ru   # векторы, сводки, рисунки
.venv/bin/python scripts/compare.py                           # сравнения EN↔RU, потолок шума, report.md
```

## Технические решения для GigaChat
- TransformerLens не поддерживает DeepseekV3, поэтому активации снимаются forward-хуками HF на выходах
  блоков `model.model.layers[i]` (без финальной нормы и MTP-слоя). BOS ставится вручную, среднее берётся с 50-го токена.
  Файлы пишутся в формате emotion_probes, векторы считает тот же `compute_emotion_vectors`.
- Считаем в bf16: на двух историях косинус bf16 и fp32 не ниже 0,99995 по всем слоям (smoke test,
  `logs/vast/smoke.json`).
- transformers 4.57 (в 5.x конфиг GigaChat не проходит строгую проверку типов).
- Слой анализа 17 = round(2/3 · 26), как у Gemma-2-2B (у обеих моделей 26 слоёв).
