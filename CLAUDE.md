# CLAUDE.md: векторы эмоций EN/RU в GigaChat3-10B

Работаем по `docs/pipeline_v3_emotion_vectors_EN_RU.pdf` (пайплайн v3). Это повторение методики Anthropic
(`docs/papers/2604.07729…`) в варианте Холлоуэлла (`docs/papers/2609.22208…`, код `external/emotion_probes`)
на русском и английском корпусах с моделью GigaChat3-10B-A1.8B-base. Гипотеза: в RU геометрия эмоций
выражена не слабее, чем в EN (проверка в `scripts/compare.py`). Общайся с пользователем по-русски.

## Инварианты метода (не менять без явного решения пользователя)
- Ключ эмоции в обоих языках — английский `id_en` из `data/emotions.csv` (131 эмоция). RU-истории про
  «испуганного» записаны с `emotion="afraid"`. «Исключительно русские» слова: ключи `ru_*`
  (`data/ru_only_emotions.csv`).
- Корпуса `data/corpora/{en,ru}/` заморожены: не редактировать и не перегенерировать.
  20 историй на эмоцию (10 тем × 2), 500 нейтральных диалогов на язык. Генератор — Claude Haiku 5.5,
  промпты в `prompts/`.
- Извлечение: среднее residual stream каждого блока по токенам с 50-го до конца; BOS вручную,
  `add_special_tokens=False`; хуки на `model.model.layers[i]` (без финальной нормы, без MTP-слоя).
- Вектор = среднее по эмоции − среднее по эмоциям; очистка: вычесть топ-PC нейтральных (50% дисперсии);
  код: `emotion_probes.probes.compute_emotion_vectors`. Новые слова: − grand mean ТОЛЬКО 131 основной
  эмоции, основное пространство не перестраивать (`src/emotion_ru/extra.py`).
- Слой анализа **17** (= round(2/3·26)), проверка устойчивости на 18.
- Математику в `src/emotion_ru/analysis_lib.py` не трогать: это копия Colab-версии из пайплайна.
- Между EN и RU сравнивать только инварианты базиса (RSA, Procrustes, ARI).
- Косинусные матрицы обоих языков рисуются в одном порядке (кластеризация EN, `results/cosine_order.json`).
- Пилотные запуски на Gemma-2-2B в репозиторий не возвращать: пользователь решил, что для эксперимента они не важны.

## Где что считается
- **GPU**: сервер vast.ai, L40S 46 ГБ. Доступ: `source scripts/remote/common.sh; vast '<cmd>'`.
  Ключ читается только группой vast-theo, поэтому ssh идёт через `sudo -n -g vast-theo ssh` (так решил
  пользователь); ключ не копировать. Перед действиями на сервере сверяйся с `/etc/vast-agents-guide.md`.
- На сервере: `/venv/main`, ставить через `uv pip`; `transformers<5` (5.x падает на конфиге GigaChat:
  `routed_scaling_factor` int); `HF_HOME=/workspace/.hf_home`; долгие задачи в tmux.
- `/workspace` **не постоянный**: после каждого запуска сразу `scripts/remote/pull.sh`.
- Аренда платная: не держать GPU без дела; остановку инстанса согласовать с пользователем.
- **Локально (CPU)**: векторы, анализ, рисунки. Окружение `.venv/` (Python 3.12, `requirements.txt`,
  `pip install -e external/emotion_probes`).

## Команды
```bash
bash scripts/remote/push.sh                 # код и корпуса -> сервер
bash scripts/remote/run_extract.sh          # EN и RU (tmux `extract`, возобновляемо)
bash scripts/remote/run_extract_ru_only.sh  # «исключительно русские» слова
bash scripts/remote/status.sh               # прогресс
bash scripts/remote/pull.sh                 # активации -> runs/giga_*/
.venv/bin/python scripts/compute_vectors.py # векторы, сводки, рисунки, giga_ru_only.json
.venv/bin/python scripts/compare.py         # гипотеза, EN↔RU, report.md
```
Новые слова: `generate_stories.py` (API) или субагенты Haiku → `data/corpora/ru_only/raw/` →
`build_corpus.py` → извлечение → `compute_vectors.py` → `compare.py`.

## Эталоны для проверки (слой 17)
- GigaChat EN: PC1 19,63%, valence 0,783, arousal 0,681, self-ARI 0,575, надёжность половин 0,841.
- GigaChat RU: PC1 16,61%, valence 0,724, arousal 0,589, self-ARI 0,453, надёжность половин 0,575.
- EN↔RU: RSA 0,64, normalized 0,764.
- Холлоуэлл (Gemma-2-27B, 171 × 1200): PC1 26,7%, valence 0,72, arousal 0,67; Anthropic (Claude): ≈27%, 0,81, 0,66.

## Git
Репозиторий TheoMeschersky/Prep-for-GC. Перед push спросить пользователя. Секреты и .pt не коммитить.
