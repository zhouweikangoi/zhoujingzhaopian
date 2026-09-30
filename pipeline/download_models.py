#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
模型离线下载器：从镜像站直接拉取模型文件，组装成 HuggingFace 本地缓存结构。

为什么不用 huggingface-cli / snapshot_download：
    hf-mirror 等镜像站的 etag HEAD 接口不稳定，hub 库的在线解析经常失败；
    本脚本用普通 HTTP GET 跟随重定向直接下载，绕过 etag 探测。

用法：
    python pipeline/download_models.py                 # 下载全部模型
    # 之后运行渲染时设置离线环境变量（见 README）：
    #   HF_HOME=<项目>/models/hf  HF_HUB_OFFLINE=1  TRANSFORMERS_OFFLINE=1
"""
import os
import sys
from pathlib import Path

import requests

PROJECT = Path(__file__).resolve().parents[1]

MODELS = [
    {
        "repo": "LiheYoung/depth-anything-small-hf",
        "files": ["config.json", "preprocessor_config.json", "model.safetensors"],
    },
    {
        # depthflow 默认估计器 DepthAnythingV2 用的就是这个（small 版本）
        "repo": "depth-anything/Depth-Anything-V2-Small-hf",
        "files": ["config.json", "preprocessor_config.json", "model.safetensors"],
    },
    {
        # RAG 检索向量模型（中文句向量，[CLS] 归一化；MIT）
        "repo": "BAAI/bge-small-zh-v1.5",
        "files": ["config.json", "model.safetensors", "tokenizer.json",
                  "tokenizer_config.json", "vocab.txt", "special_tokens_map.json"],
    },
    # 修复/上色等后续模型在此追加
]

ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")


def cache_dir(repo: str) -> Path:
    """模型在 HF_HOME 下的缓存目录（HF 标准布局，离线模式可直接解析）"""
    safe = repo.replace("/", "--")
    return PROJECT / "models" / "hf" / "hub" / f"models--{safe}"


def download(repo: str, fname: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [跳过] {fname} 已存在 ({dest.stat().st_size/1e6:.1f} MB)")
        return
    url = f"{ENDPOINT}/{repo}/resolve/main/{fname}"
    print(f"  [下载] {url}")
    with requests.get(url, stream=True, allow_redirects=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total:
                    pct = done * 100 // total
                    print(f"\r    {done/1e6:7.1f}/{total/1e6:.1f} MB ({pct}%)", end="", flush=True)
        print()
        if total and done != total:
            tmp.unlink(missing_ok=True)
            sys.exit(f"下载不完整: {fname}")
        tmp.rename(dest)


def main() -> None:
    for m in MODELS:
        repo, snap = m["repo"], cache_dir(m["repo"]) / "snapshots" / "offline"
        print(f"== {repo} ==")
        refs = cache_dir(repo) / "refs" / "main"
        refs.parent.mkdir(parents=True, exist_ok=True)
        refs.write_text("offline", encoding="utf-8")  # refs/main -> 快照名
        for fname in m["files"]:
            download(repo, fname, snap / fname)
        print(f"  缓存位置: {snap}")
    print("\n完成。渲染时请设置: HF_HOME=%s HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1"
          % (PROJECT / "models" / "hf"))


if __name__ == "__main__":
    main()
