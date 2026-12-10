# CLAUDE.md: векторы эмоций EN/RU (Gemma-2-2B и GigaChat3-10B)

Работаем по `docs/pipeline_v3_emotion_vectors_EN_RU.pdf` (пайплайн v3). Это повторение методики Anthropic
(`docs/papers/2604.07729…`) в варианте Холлоуэлла (`docs/papers/2609.22208…`, код `external/emotion_probes`)
на двух языках. Запуски: **A** Gemma EN, **B** Gemma RU (сделаны в Colab, данные скачаны с Drive),
**C** GigaChat EN, **D** GigaChat RU (делаются здесь, на арендованной GPU). Общайся с пользователем по-русски.

## Инварианты метода (не менять без явного решения пользователя)
- Ключ эмоции в обоих языках — английский `id_en` из `data/emotions.csv` (131 эмоция). RU-истории про
  «испуганного» записаны с `emotion="afraid"`.
- Корпуса `data/corpora/{en,ru}/` заморожены (почищены в Colab): не редактировать, не перегенерировать.
  20 историй на эмоцию (10 тем × 2), 500 нейтральных диалогов на язык.
- Извлечение: среднее residual stream каждого блока по токенам с 50-го до конца; BOS вручную,
  `add_special_tokens=False`; хуки на `model.model.layers[i]` (без финальной нормы, без MTP-слоя).
- Вектор = среднее по эмоции − среднее по эмоциям; очистка: вычесть топ-PC нейтральных (50% дисперсии);
  код: `emotion_probes.probes.compute_emotion_vectors`.
- Слой анализа **17** (= round(2/3·26) для обеих моделей), проверка устойчивости на 18.
- Анализ: `src/emotion_ru/analysis_lib.py`. Это копия Colab-версии, математику не трогать.
- Сравнивать между запусками только инварианты базиса (RSA, Procrustes, ARI), а не векторы напрямую.

## Где что считается
- **GPU (GigaChat)**: сервер vast.ai, L40S 46 ГБ. Доступ: `source scripts/remote/common.sh; vast '<cmd>'`.
  Ключ читается только группой vast-theo, поэтому ssh идёт через `sudo -n -g vast-theo ssh` (так решил
  пользователь); ключ не копировать. Перед действиями на сервере сверяйся с `/etc/vast-agents-guide.md`.
- На сервере: `/venv/main`, ставить через `uv pip`; `transformers<5` (5.x падает на конфиге GigaChat:
  `routed_scaling_factor` int); `HF_HOME=/workspace/.hf_home`; долгие задачи в tmux.
- `/workspace` **не постоянный**: после каждого запуска сразу `scripts/remote/pull.sh`.
- Аренда платная: не держать GPU без дела; остановку инстанса согласовать с пользователем.
- **Локально (CPU)**: векторы, анализ, рисунки. Окружение `.venv/` (Python 3.12, torch CPU,
  `pip install -e external/emotion_probes`).

## Команды
```bash
.venv/bin/python scripts/fetch_drive.py           # данные первой части с Google Drive
bash scripts/remote/push.sh                       # код и корпуса -> сервер
bash scripts/remote/run_extract.sh                # запуски C и D (tmux `extract`, возобновляемо)
bash scripts/remote/status.sh                     # прогресс
bash scripts/remote/pull.sh                       # активации -> runs/giga_*/
.venv/bin/python scripts/compute_vectors.py giga_en giga_ru   # раздел 5.3
.venv/bin/python scripts/compare.py               # раздел 6 -> results/
```

## Структура
- `data/`: emotions.csv, topics.json, corpora (в git).
- `runs/<model>_<lang>/data/{activations,vectors}/`: .pt (не в git; Gemma — с Drive, GigaChat — с сервера).
- `results/`: png, `*_summary.json`, csv, `report.md` (в git).
- `src/emotion_ru/`: extract_hf.py (сервер), smoke_test.py, analysis_lib.py.
- `docs/`: пайплайн, статьи, `colab/` (исходники из Colab для справки).

## Эталоны для проверки
- Gemma EN (Colab): PC1 19,89%, valence r 0,706, arousal r 0,685, self-ARI 0,529;
  Gemma RU: PC1 13,06%, valence r 0,600, arousal r 0,546, self-ARI 0,448.
- GigaChat EN (C, 10.12.2026): PC1 19,63%, valence 0,783, arousal 0,681, self-ARI 0,575;
  GigaChat RU (D): PC1 16,61%, valence 0,724, arousal 0,589, self-ARI 0,453.
- Автор, 2B base, 171 эмоция × 1200: PC1 31,62 / 12,75 / 11,52; valence 0,711; arousal 0,499; self-ARI 0,717.

## Git
Репозиторий TheoMeschersky/Prep-for-GC. Перед push спросить пользователя. Секреты и .pt не коммитить.
