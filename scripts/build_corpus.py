"""Разбор сырых ответов генератора в stories.jsonl и проверка на утечку слова эмоции.

Сырые ответы лежат по одному файлу на запрос: <corpus>/raw/<emotion>__<topic_id>.txt
(их пишет scripts/generate_stories.py). Каждый ответ содержит 2 истории в формате
[story 1] / [story 2]; разбор тем же `_parse_batched_stories`, что в emotion_probes
(если заголовков нет, он делит текст по абзацам).

Поле `topic` — английский текст темы (как во всём корпусе: по нему делятся половины тем
для потолка шума). Проверка утечки: лемма слова эмоции (pymorphy3) и его основа не должны
встречаться в тексте.

  .venv/bin/python scripts/build_corpus.py data/corpora/ru_only --emotions data/ru_only_emotions.csv
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
N_PER_CALL = 2


def leak_check(text: str, word: str, morph) -> list[str]:
    """Слова текста с той же основой, что у эмоции (первые 4 буквы леммы: «тоск», «пошл»).

    Проверка намеренно грубая (ловит «тоска», «тосковать», «пошлость»); единственное
    исключение — формы глагола «пойти» («пошла», «пошли»), омонимичные основе «пошл».
    """
    stem = morph.parse(word)[0].normal_form[:4]
    hits = []
    for w in re.findall(r"[а-яё]+", text.lower()):
        nf = morph.parse(w)[0].normal_form
        if (w.startswith(stem) or nf.startswith(stem)) and nf not in {"пойти", "прийти"}:
            hits.append(w)
    return hits


def main() -> int:
    from emotion_probes.generation import _parse_batched_stories
    import pymorphy3

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("corpus", help="папка корпуса, например data/corpora/ru_only")
    ap.add_argument("--emotions", required=True, help="csv со списком эмоций")
    ap.add_argument("--key-col", default="key")
    ap.add_argument("--word-col", default="ru")
    a = ap.parse_args()

    corpus = Path(a.corpus)
    topics = {t["id"]: t for t in json.load(open(REPO / "data/topics.json", encoding="utf-8"))}
    emos = pd.read_csv(a.emotions)
    morph = pymorphy3.MorphAnalyzer()

    out, problems = [], []
    for key, word in zip(emos[a.key_col].str.strip(), emos[a.word_col].str.strip()):
        for tid in sorted(topics):
            raw_path = corpus / "raw" / f"{key}__{tid:02d}.txt"
            if not raw_path.exists():
                problems.append(f"нет ответа: {raw_path.name}")
                continue
            parts = _parse_batched_stories(raw_path.read_text(encoding="utf-8"), expected=N_PER_CALL)
            if len(parts) != N_PER_CALL:
                problems.append(f"{raw_path.name}: разобрано {len(parts)} историй")
            for text in parts:
                text = " ".join(text.split())  # абзацы внутри истории склеиваем в один
                if re.search("[а-яё]", word.lower()):
                    leaks = leak_check(text, word, morph)
                else:  # английское слово: точное совпадение (как в пайплайне, раздел 1.5)
                    leaks = re.findall(r"\b" + re.escape(word) + r"\b", text, re.I)
                if leaks:
                    problems.append(f"утечка {key}/{tid}: {leaks}")
                out.append({"emotion": key, "topic": topics[tid]["en"], "text": text})

    with open(corpus / "stories.jsonl", "w", encoding="utf-8") as f:
        for s in out:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    words = [len(s["text"].split()) for s in out]
    print(f"{len(out)} историй -> {corpus / 'stories.jsonl'}; слов: мин {min(words)}, "
          f"медиана {sorted(words)[len(words) // 2]}, макс {max(words)}")
    print("проблемы:", *problems, sep="\n  ") if problems else print("проблем нет")
    return 1 if any(p.startswith(("нет", "утечка")) for p in problems) else 0


if __name__ == "__main__":
    sys.exit(main())
