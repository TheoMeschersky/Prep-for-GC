#!/usr/bin/env bash
# Запустить на сервере извлечение активаций GigaChat в tmux-сессии `extract`:
# сначала EN (запуск C), затем RU (запуск D). Возобновляемо: перезапуск продолжит с места.
# Прогресс: scripts/remote/status.sh
set -euo pipefail
source "$(dirname "$0")/common.sh"
vast "tmux has-session -t extract 2>/dev/null && { echo 'сессия extract уже идёт'; exit 1; } ; \
  tmux new-session -d -s extract 'cd $VAST_DIR && source /venv/main/bin/activate && export HF_HOME=/workspace/.hf_home PYTHONPATH=$VAST_DIR/src TQDM_DISABLE=1 && \
  for L in en ru; do python -m emotion_ru.extract_hf --lang \$L --run runs/giga_\$L >> logs/extract_\$L.log 2>&1 || exit 1; done; echo ALL_DONE >> logs/extract_ru.log' && echo started"
