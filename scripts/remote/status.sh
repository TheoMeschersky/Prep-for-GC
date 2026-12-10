#!/usr/bin/env bash
# Состояние сервера: GPU, tmux-сессии, хвосты логов, число готовых файлов активаций.
source "$(dirname "$0")/common.sh"
vast "nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; tmux ls 2>/dev/null; \
  for L in en ru; do echo \"--- \$L: \$(ls $VAST_DIR/runs/giga_\$L/data/activations/*__canonical.pt 2>/dev/null | wc -l)/131 эмоций, neutral: \$(test -f $VAST_DIR/runs/giga_\$L/data/activations/neutral.pt && echo да || echo нет)\"; \
  tail -n 2 $VAST_DIR/logs/extract_\$L.log 2>/dev/null; done"
