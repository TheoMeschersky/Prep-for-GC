"""Smoke test извлекателя на GigaChat перед полными запусками C и D.

Проверяет: тип модели и размеры (26 слоёв, 1536), поведение BOS, распределение длин
текстов в токенах (EN/RU), форму и конечность активаций на 5 историях каждого языка,
скорость, и (флаг --fp32) расхождение bf16 и fp32 на 2 историях (косинус по слоям,
fp32-копия считается на CPU). Результат печатается и пишется в JSON.

  python -m emotion_ru.smoke_test --corpora data/corpora --out logs/smoke.json --fp32
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from emotion_ru.extract_hf import MODEL_ID, HFExtractor, read_jsonl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpora", default="data/corpora")
    ap.add_argument("--out", default="logs/smoke.json")
    ap.add_argument("--fp32", action="store_true")
    a = ap.parse_args()
    rep: dict = {}

    t = time.time()
    ex = HFExtractor(MODEL_ID, torch.bfloat16)
    cfg = ex.model.config
    rep["load_sec"] = round(time.time() - t, 1)
    rep["model_type"] = cfg.model_type
    rep["n_layers"], rep["d_model"] = ex.n_layers, ex.d_model
    rep["layer_class"] = type(ex.layers[0]).__name__
    rep["gpu_mem_gb"] = round(torch.cuda.memory_allocated() / 2**30, 2)
    rep["bos"] = [ex.tok.bos_token, ex.tok.bos_token_id]
    rep["tok_test_default"] = ex.tok("тест").input_ids[:5]
    rep["tok_test_nospecial"] = ex.tok("тест", add_special_tokens=False).input_ids[:5]
    print(json.dumps(rep, ensure_ascii=False, indent=1), flush=True)
    assert cfg.model_type == "deepseek_v3" and ex.n_layers == 26 and ex.d_model == 1536

    texts = {}
    for lang in ["en", "ru"]:
        S = read_jsonl(Path(a.corpora) / lang / "stories.jsonl")
        N = read_jsonl(Path(a.corpora) / lang / "neutral_dialogues.jsonl")
        lens = np.array([len(ex.token_ids(s["text"])) for s in S])
        nlens = np.array([len(ex.token_ids(s["text"])) for s in N])
        rep[f"{lang}_story_tokens"] = dict(min=int(lens.min()), median=int(np.median(lens)),
                                           p99=int(np.percentile(lens, 99)), max=int(lens.max()),
                                           n_le_51=int((lens <= 51).sum()))
        rep[f"{lang}_neutral_tokens"] = dict(median=int(np.median(nlens)), max=int(nlens.max()))
        texts[lang] = [s["text"] for s in S[:5]]
        torch.cuda.synchronize(); t = time.time()
        A = ex.extract(texts[lang])
        torch.cuda.synchronize()
        rep[f"{lang}_sec_per_story"] = round((time.time() - t) / len(texts[lang]), 3)
        rep[f"{lang}_shape"] = list(A.shape)
        rep[f"{lang}_finite"] = bool(torch.isfinite(A).all())
        rep[f"{lang}_norm_by_layer"] = [round(x, 1) for x in A.norm(dim=-1).mean(0).tolist()]
        texts[f"{lang}_acts"] = A
    rep["peak_gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    print(json.dumps({k: v for k, v in rep.items() if "norm" not in k}, ensure_ascii=False, indent=1), flush=True)

    if a.fp32:
        from transformers import AutoModelForCausalLM
        bf = {lang: texts[f"{lang}_acts"][:1] for lang in ["en", "ru"]}
        del ex.model; torch.cuda.empty_cache()
        t = time.time()
        ex32 = HFExtractor.__new__(HFExtractor)
        ex32.tok, ex32.max_tokens, ex32.n_truncated, ex32._buf = ex.tok, None, 0, {}
        ex32.model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32, device_map="cpu").eval()
        ex32.layers = ex32.model.model.layers; ex32.n_layers = len(ex32.layers)
        ex32._handles = [l.register_forward_hook(ex32._hook(i)) for i, l in enumerate(ex32.layers)]
        for lang in ["en", "ru"]:
            A32 = ex32.extract(texts[lang][:1])
            c = torch.nn.functional.cosine_similarity(A32[0], bf[lang][0], dim=-1)
            rep[f"{lang}_bf16_vs_fp32_cos"] = dict(min=round(c.min().item(), 6),
                                                   L17=round(c[17].item(), 6),
                                                   by_layer=[round(x, 5) for x in c.tolist()])
        rep["fp32_sec"] = round(time.time() - t, 1)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if "by_layer" not in str(v) and "norm" not in k},
                     ensure_ascii=False, indent=1))
    for lang in ["en", "ru"]:
        if f"{lang}_bf16_vs_fp32_cos" in rep:
            print(lang, "bf16 vs fp32 cos: min", rep[f"{lang}_bf16_vs_fp32_cos"]["min"],
                  "L17", rep[f"{lang}_bf16_vs_fp32_cos"]["L17"])
    print("SMOKE_DONE")


if __name__ == "__main__":
    main()
