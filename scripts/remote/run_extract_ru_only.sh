#!/usr/bin/env bash
# «Исключительно русские» эмоции (data/corpora/ru_only) на GigaChat: активации в
# runs/giga_ru/data/activations_ru_only/, очистка потом по neutral.pt основного RU-запуска.
set -euo pipefail
source "$(dirname "$0")/common.sh"
vast "cd $VAST_DIR && tmux new-session -d -s extract_ru_only 'source /venv/main/bin/activate; export HF_HOME=/workspace/.hf_home TQDM_DISABLE=1 PYTHONPATH=src; python -m emotion_ru.extract_hf --lang ru_only --run runs/giga_ru --act-subdir activations_ru_only --skip-neutral >> logs/extract_ru_only.log 2>&1; echo ALL_DONE >> logs/extract_ru_only.log'"
echo "запущено: tmux extract_ru_only; лог logs/extract_ru_only.log"
