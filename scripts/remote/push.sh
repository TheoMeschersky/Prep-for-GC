#!/usr/bin/env bash
# Отправить на сервер код (src/) и корпуса (data/). Без активаций и моделей.
set -euo pipefail
source "$(dirname "$0")/common.sh"
vast "mkdir -p $VAST_DIR/logs $VAST_DIR/runs"
vrsync --delete "$REPO/src/" "$VAST_HOST:$VAST_DIR/src/"
vrsync "$REPO/data/emotions.csv" "$REPO/data/topics.json" "$VAST_HOST:$VAST_DIR/data/"
vrsync --delete "$REPO/data/corpora/" "$VAST_HOST:$VAST_DIR/data/corpora/"
