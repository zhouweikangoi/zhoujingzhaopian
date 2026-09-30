#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
史料库检索件（RAG · 检索端）

- 语料：assets/corpus/*.jsonl，每行一条史料 {"id","text","source","year"}
- 向量：BAAI/bge-small-zh-v1.5（models/hf 离线缓存；transformers 加载，[CLS] 向量归一化）
- 检索：余弦 top-k（语料量级小，numpy 足够，不引入向量库）
- 兜底：bge 加载失败时退化为字符二元组重合度检索，保证交互链路永不断
"""
import json
import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
# 离线缓存环境变量必须先于 transformers 导入设置
os.environ.setdefault("HF_HOME", str(PROJECT / "models" / "hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np

CORPUS_DIR = PROJECT / "assets" / "corpus"
BGE = "BAAI/bge-small-zh-v1.5"


def _bge_local_dir() -> Path | None:
    """bge 本地快照目录（download_models.py 的离线布局）；存在才返回"""
    d = PROJECT / "models" / "hf" / "hub" / "models--BAAI--bge-small-zh-v1.5" / "snapshots" / "offline"
    return d if (d / "config.json").exists() else None


def _bigrams(s: str) -> set:
    s = "".join(ch for ch in s if not ch.isspace())
    return {s[i:i + 2] for i in range(len(s) - 1)} or {s}


def load_corpus() -> list[dict]:
    entries = []
    for f in sorted(CORPUS_DIR.glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


class RagStore:
    def __init__(self):
        self.entries = load_corpus()
        if not self.entries:
            raise RuntimeError(f"语料为空：{CORPUS_DIR}")
        try:
            self._embed = self._load_bge()
        except Exception as e:  # noqa: BLE001 —— 兜底检索保证链路可用
            print(f"[rag] bge 加载失败（{e}），退化为关键词检索", file=sys.stderr)
            self._embed = None
        self.vecs = self._embed([e["text"] for e in self.entries]) if self._embed else None
        self.grams = [_bigrams(e["text"]) for e in self.entries]

    def _load_bge(self):
        import torch
        import transformers
        # 直接用本地快照目录加载，彻底绕开 hub 联网判定
        # （网页模式 gradio 先于本模块导入，会提前固化 huggingface_hub 的 offline 状态）
        local = (PROJECT / "models" / "hf" / "hub" / "models--BAAI--bge-small-zh-v1.5"
                 / "snapshots" / "offline")
        src = str(local) if (local / "config.json").exists() else BGE
        tok = transformers.AutoTokenizer.from_pretrained(src)
        model = transformers.AutoModel.from_pretrained(src)
        model.eval()

        def embed(texts: list[str]) -> np.ndarray:
            out = []
            with torch.no_grad():
                for i in range(0, len(texts), 16):
                    enc = tok(texts[i:i + 16], padding=True, truncation=True,
                              max_length=256, return_tensors="pt")
                    cls = model(**enc).last_hidden_state[:, 0]
                    out.append(torch.nn.functional.normalize(cls, dim=1).numpy())
            return np.concatenate(out)

        return embed

    def search(self, query: str, k: int = 3) -> list[dict]:
        if self._embed is not None:
            q = self._embed([query])[0]
            scores = self.vecs @ q
        else:
            gq = _bigrams(query)
            scores = np.array([len(gq & g) / max(len(gq), 1) for g in self.grams])
        order = np.argsort(-scores)[:k]
        return [dict(self.entries[i], score=float(scores[i])) for i in order]


if __name__ == "__main__":
    store = RagStore()
    for h in store.search(sys.argv[1] if len(sys.argv) > 1 else "红军哪一年到达陕北"):
        print(f"{h['score']:.3f}  {h['id']}  {h['text'][:40]}")
