"""Скачать результаты первой части (Colab, Gemma) с публичной папки Google Drive.

Папка Drive `emotion_ru/` раскладывается по структуре репозитория:
    emotions.csv, topics.json   -> data/
    corpora/                    -> data/corpora/
    runs/                       -> runs/            (активации и векторы Gemma, .pt в .gitignore)
    results/                    -> results/
    analysis_lib.py             -> docs/colab/analysis_lib_colab.py  (исходник из Colab, для справки)

Уже скачанные файлы с тем же размером пропускаются, поэтому скрипт можно перезапускать.
Запуск: .venv/bin/python scripts/fetch_drive.py [--skip-activations]
"""
from __future__ import annotations

import argparse
import html
import re
import sys
import urllib.request
from pathlib import Path

ROOT_ID = "1-clDqJxLp2dJiGIUEwCriuHqUHkJrqBl"
REPO = Path(__file__).resolve().parents[1]
SKIP_NAMES = {"__pycache__"}

ENTRY = re.compile(
    r'<a href="([^"]+)"[^>]*>.*?<div class="flip-entry-title">(.*?)</div>', re.S
)


def list_folder(folder_id: str) -> list[tuple[str, str, bool]]:
    """(name, id, is_dir) для каждого элемента публичной папки."""
    url = f"https://drive.google.com/embeddedfolderview?id={folder_id}"
    page = urllib.request.urlopen(url, timeout=60).read().decode()
    out = []
    for href, name in ENTRY.findall(page):
        name = html.unescape(name)
        if "/folders/" in href:
            out.append((name, href.split("/folders/")[1].split("?")[0], True))
        else:
            out.append((name, href.split("/d/")[1].split("/")[0], False))
    return out


def target_for(rel: Path) -> Path | None:
    parts = rel.parts
    if parts[0] in ("emotions.csv", "topics.json"):
        return REPO / "data" / parts[0]
    if parts[0] == "corpora":
        return REPO / "data" / rel
    if parts[0] in ("runs", "results"):
        return REPO / rel
    if parts[0] == "analysis_lib.py":
        return REPO / "docs" / "colab" / "analysis_lib_colab.py"
    return None


def download(file_id: str, dest: Path) -> None:
    url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=300) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    head = tmp.read_bytes()[:200]
    if head.lstrip().lower().startswith(b"<!doctype html") or b"<html" in head.lower():
        tmp.unlink()
        raise RuntimeError(f"Drive вернул HTML вместо файла: {dest}")
    tmp.rename(dest)


def walk(folder_id: str, rel: Path, args, stats):
    for name, fid, is_dir in list_folder(folder_id):
        if name in SKIP_NAMES:
            continue
        r = rel / name
        if is_dir:
            if args.skip_activations and name == "activations":
                continue
            walk(fid, r, args, stats)
            continue
        dest = target_for(r)
        if dest is None:
            print("  пропуск (нет правила):", r)
            continue
        if dest.exists() and dest.stat().st_size > 0:
            stats["skipped"] += 1
            continue
        download(fid, dest)
        stats["downloaded"] += 1
        print("  ", r, "->", dest.relative_to(REPO), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-activations", action="store_true",
                    help="не качать runs/*/data/activations (≈1,3 ГБ)")
    args = ap.parse_args()
    stats = {"downloaded": 0, "skipped": 0}
    walk(ROOT_ID, Path(), args, stats)
    print(stats)
    return 0


if __name__ == "__main__":
    sys.exit(main())
