# Общие настройки доступа к арендованной GPU (vast.ai). Подключать через `source`.
# Ключ сервера /etc/vast-theo/id_ed25519 читается только группой vast-theo, поэтому ssh
# запускается от имени текущего пользователя, но с группой vast-theo (`sudo -g`, без -u).
VAST_SSH="sudo -n -g vast-theo ssh -o BatchMode=yes -o LogLevel=ERROR"
VAST_HOST="vast"
VAST_DIR="/workspace/emotion_ru"          # НЕ постоянный том: при recycle/destroy исчезает
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# Код выхода — от ssh (а не от grep, который фильтрует баннер vast.ai).
vast() {
  $VAST_SSH "$VAST_HOST" "$@" 2>&1 | { grep -v -E '^(Welcome to vast.ai|Have fun!|AI agents: READ)' || true; }
  return "${PIPESTATUS[0]}"
}
vrsync() { rsync -az --info=stats1 -e "$VAST_SSH" "$@"; }
