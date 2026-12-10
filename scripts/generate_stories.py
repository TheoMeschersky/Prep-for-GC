"""Генерация историй через Anthropic API (Claude Haiku 5.5), по 2 истории на запрос.

Для каждой эмоции и каждой из 10 тем (data/topics.json) — один запрос с промптом
prompts/story_prompt_<lang>.txt; сырой ответ сохраняется в <out>/raw/<key>__<topic_id>.txt
(повторный запуск пропускает готовые). Затем scripts/build_corpus.py разбирает ответы в
<out>/stories.jsonl и проверяет утечку слова эмоции.

Нужен ANTHROPIC_API_KEY в окружении.

  # «исключительно русские» эмоции (то, что сделано в этом репозитории):
  python scripts/generate_stories.py --lang ru --emotions data/ru_only_emotions.csv --out data/corpora/ru_only
  python scripts/build_corpus.py data/corpora/ru_only --emotions data/ru_only_emotions.csv
  # основной корпус с нуля (131 эмоция; в репозитории он уже лежит, заморожен):
  python scripts/generate_stories.py --lang en --emotions data/emotions.csv --key-col id_en --word-col id_en --out /tmp/en
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
MODEL = "claude-haiku-5-5"
N_PER_CALL = 2
MAX_TOKENS = 4000


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", required=True, choices=["en", "ru"])
    ap.add_argument("--emotions", required=True)
    ap.add_argument("--key-col", default="key", help="колонка с ключом эмоции (имя файлов, поле emotion)")
    ap.add_argument("--word-col", default="ru", help="колонка со словом, которое подставляется в промпт")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=MODEL)
    a = ap.parse_args()

    import anthropic

    client = anthropic.Anthropic()
    template = (REPO / f"prompts/story_prompt_{a.lang}.txt").read_text(encoding="utf-8").strip()
    topics = json.load(open(REPO / "data/topics.json", encoding="utf-8"))
    emos = pd.read_csv(a.emotions)
    raw = Path(a.out) / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    for key, word in zip(emos[a.key_col].str.strip(), emos[a.word_col].str.strip()):
        for t in topics:
            path = raw / f"{key}__{t['id']:02d}.txt"
            if path.exists():
                continue
            prompt = template.format(n_stories=N_PER_CALL, topic=t[a.lang], emotion=word)
            for attempt in range(5):
                try:
                    msg = client.messages.create(model=a.model, max_tokens=MAX_TOKENS,
                                                 messages=[{"role": "user", "content": prompt}])
                    break
                except (anthropic.RateLimitError, anthropic.APIConnectionError, anthropic.InternalServerError):
                    time.sleep(2 ** attempt)
            else:
                print(f"не удалось: {key} / {t['id']}", file=sys.stderr)
                continue
            text = "".join(b.text for b in msg.content if b.type == "text")
            path.write_text(text.strip() + "\n", encoding="utf-8")
            print(f"{key} / {t['id']}: {len(text.split())} слов", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
