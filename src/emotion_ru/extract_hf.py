"""Извлечение активаций residual stream через forward-хуки HF (пайплайн v3, раздел 5.2).

Точная копия логики `_mean_resid_post_single` из emotion_probes/activations.py, но без
TransformerLens (он не поддерживает DeepseekV3 / GigaChat):
  * BOS добавляется вручную, `add_special_tokens=False` (как `to_tokens` в TL);
  * хуки на `model.model.layers[i]` дают ровно выход каждого блока: без финальной
    нормализации и без MTP-слоя;
  * среднее по токенам с 50-го до конца (если история короче, то с 1-го);
  * результат float32 на CPU, форма (n_layers, d_model).

Файлы пишутся в формате репозитория emotion_probes, чтобы векторы потом считал тот же
`compute_emotion_vectors`:
  <run>/data/activations/{emotion}__canonical.pt  dict(emotion, variant, activations[n,L,d], story_indices)
  <run>/data/activations/neutral.pt               tensor[n_neutral, L, d]

Запуск возобновляемый: готовые файлы пропускаются, запись атомарная (.tmp -> rename).

Примеры (на сервере):
  python -m emotion_ru.extract_hf --lang en --corpora data/corpora --run runs/giga_en
  python -m emotion_ru.extract_hf --lang ru_only --run runs/giga_ru \
      --act-subdir activations_ru_only --skip-neutral        # «исключительно русские» эмоции
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from tqdm.auto import tqdm

MODEL_ID = "ai-sage/GigaChat3-10B-A1.8B-base"
SKIP_FIRST_N = 50  # Config.skip_first_n_tokens в emotion_probes


class HFExtractor:
    def __init__(self, model_id: str = MODEL_ID, dtype: torch.dtype = torch.bfloat16,
                 device: str = "cuda", max_tokens: int | None = None):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.dtype = dtype
        self.max_tokens = max_tokens
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=dtype, device_map=device
        )
        self.model.eval()
        self.layers = self.model.model.layers
        self.n_layers = len(self.layers)
        self.d_model = self.model.config.hidden_size
        self._buf: dict[int, torch.Tensor] = {}
        self._handles = [l.register_forward_hook(self._hook(i)) for i, l in enumerate(self.layers)]
        self.n_truncated = 0

    def _hook(self, i: int):
        def h(_mod, _inp, out):
            self._buf[i] = (out[0] if isinstance(out, tuple) else out).detach()
        return h

    def token_ids(self, text: str) -> list[int]:
        ids = self.tok(text, add_special_tokens=False).input_ids
        ids = [self.tok.bos_token_id] + ids  # BOS вручную, как to_tokens в TL
        if self.max_tokens is not None and len(ids) > self.max_tokens:
            ids = ids[: self.max_tokens]
            self.n_truncated += 1
        return ids

    @torch.no_grad()
    def mean_resid(self, text: str, skip: int = SKIP_FIRST_N) -> torch.Tensor:
        ids = self.token_ids(text)
        x = torch.tensor([ids], device=self.model.device)
        L = x.shape[1]
        start = skip if L > skip + 1 else min(1, L - 1)
        self._buf.clear()
        self.model(input_ids=x, use_cache=False)
        return torch.stack(
            [self._buf[i][0, start:].float().mean(0).cpu() for i in range(self.n_layers)]
        )  # (n_layers, d_model)

    def extract(self, texts: list[str], desc: str = "") -> torch.Tensor:
        return torch.stack([self.mean_resid(t) for t in tqdm(texts, desc=desc, leave=False)])


def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def run(args) -> None:
    corpora = Path(args.corpora) / args.lang
    act = Path(args.run) / "data" / args.act_subdir
    act.mkdir(parents=True, exist_ok=True)

    stories = read_jsonl(corpora / "stories.jsonl")
    groups: dict[str, list[int]] = {}
    for i, s in enumerate(stories):
        groups.setdefault(s["emotion"], []).append(i)
    todo = [e for e in groups if not (act / f"{e}__canonical.pt").exists()]
    neutral_path = act / "neutral.pt"
    if args.skip_neutral:  # дополнительные эмоции: очистка берёт neutral.pt основного запуска
        neutral_path = Path(args.run) / "data" / "activations" / "neutral.pt"
    print(f"[{args.lang}] историй {len(stories)}, эмоций {len(groups)}, осталось {len(todo)}; "
          f"neutral {'готов' if neutral_path.exists() else 'нет'}", flush=True)
    if not todo and neutral_path.exists():
        return

    ex = HFExtractor(args.model, getattr(torch, args.dtype), max_tokens=args.max_tokens)
    meta = dict(model=args.model, dtype=args.dtype, lang=args.lang, n_layers=ex.n_layers,
                d_model=ex.d_model, skip_first_n=SKIP_FIRST_N, max_tokens=args.max_tokens,
                bos_token_id=ex.tok.bos_token_id,
                transformers=__import__("transformers").__version__, torch=torch.__version__,
                started=datetime.now(timezone.utc).isoformat())
    meta_path = Path(args.run) / ("extract_meta.json" if args.act_subdir == "activations"
                                  else f"extract_meta_{args.act_subdir}.json")
    meta_path.write_text(json.dumps(meta, indent=1))

    t0 = time.time()
    for k, e in enumerate(todo, 1):
        idx = groups[e]
        acts = ex.extract([stories[i]["text"] for i in idx], desc=e)
        if not torch.isfinite(acts).all():
            raise RuntimeError(f"NaN/inf в активациях эмоции {e}")
        _atomic_save({"emotion": e, "variant": "canonical", "activations": acts,
                      "story_indices": idx}, act / f"{e}__canonical.pt")
        el = time.time() - t0
        print(f"[{args.lang}] {k}/{len(todo)} {e}: {tuple(acts.shape)}  "
              f"{el/60:.1f} мин, осталось ≈{el/k*(len(todo)-k)/60:.1f} мин", flush=True)

    if not neutral_path.exists():
        neutral = [d["text"] for d in read_jsonl(corpora / "neutral_dialogues.jsonl")]
        acts = ex.extract(neutral, desc="neutral")
        if not torch.isfinite(acts).all():
            raise RuntimeError("NaN/inf в нейтральных активациях")
        _atomic_save(acts, neutral_path)
        print(f"[{args.lang}] neutral: {tuple(acts.shape)}", flush=True)

    meta.update(finished=datetime.now(timezone.utc).isoformat(), n_truncated=ex.n_truncated,
                minutes=round((time.time() - t0) / 60, 1))
    meta_path.write_text(json.dumps(meta, indent=1))
    print(f"[{args.lang}] DONE за {meta['minutes']} мин; обрезано текстов: {ex.n_truncated}", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", required=True, help="папка корпуса в --corpora: en, ru или ru_only")
    ap.add_argument("--corpora", default="data/corpora")
    ap.add_argument("--run", required=True, help="например runs/giga_en")
    ap.add_argument("--act-subdir", default="activations",
                    help="куда писать активации внутри <run>/data (для ru_only: activations_ru_only)")
    ap.add_argument("--skip-neutral", action="store_true",
                    help="не считать neutral.pt (берётся из <run>/data/activations)")
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="обрезка длинных текстов (только при OOM; одинаково для EN и RU)")
    run(ap.parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
