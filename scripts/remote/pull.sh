#!/usr/bin/env bash
# Забрать с сервера активации GigaChat и логи: runs/giga_*/ и logs/ -> локальный репозиторий.
set -euo pipefail
source "$(dirname "$0")/common.sh"
vrsync --exclude '*.tmp' "$VAST_HOST:$VAST_DIR/runs/" "$REPO/runs/"
mkdir -p "$REPO/logs/vast"
vrsync "$VAST_HOST:$VAST_DIR/logs/" "$REPO/logs/vast/"
