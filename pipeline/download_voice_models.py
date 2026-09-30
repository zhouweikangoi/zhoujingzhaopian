#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
语音栈模型下载器（hf-mirror 直连，断点续传）

- GPT-SoVITS 预训练（lj1995/GPT-SoVITS）-> third_party/GPT-SoVITS/GPT_SoVITS/pretrained_models/
  只取推理必需：chinese-hubert-base / chinese-roberta-wwm-ext-large / gsv-v2final-pretrained
- CosyVoice2-0.5B（FunAudioLLM/CosyVoice2-0.5B）-> third_party/CosyVoice/pretrained_models/CosyVoice2-0.5B/
  整仓快照

用法：python pipeline/download_voice_models.py [gptsovits|cosyvoice|all]
"""
import re
import subprocess
import sys
import time
from pathlib import Path

import requests

PROJECT = Path(__file__).resolve().parents[1]
MIRROR = "https://hf-mirror.com"

REPOS = {
    "gptsovits": {
        "repo": "lj1995/GPT-SoVITS",
        "dest": PROJECT / "third_party" / "GPT-SoVITS" / "GPT_SoVITS" / "pretrained_models",
        # 保留子目录（v2 推理必需），其余（v1 旧权重/演示素材）跳过
        "include": re.compile(
            r"^(/?)(chinese-hubert-base|chinese-roberta-wwm-ext-large|gsv-v2final-pretrained)/.+"),
    },
    "cosyvoice": {
        "repo": "FunAudioLLM/CosyVoice2-0.5B",
        "dest": PROJECT / "third_party" / "CosyVoice" / "pretrained_models" / "CosyVoice2-0.5B",
        "include": None,  # 全部文件
    },
}


def list_files(repo: str) -> list[str]:
    r = requests.get(f"{MIRROR}/api/models/{repo}", timeout=30)
    r.raise_for_status()
    return [s["rfilename"] for s in r.json().get("siblings", [])]


def fetch(repo: str, fname: str, dest: Path) -> None:
    url = f"{MIRROR}/{repo}/resolve/main/{fname}"
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    # 断点续传
    start = tmp.stat().st_size if tmp.exists() else 0
    headers = {"Range": f"bytes={start}-"} if start else {}
    with requests.get(url, stream=True, allow_redirects=True, timeout=60, headers=headers) as r:
        if r.status_code == 416:  # 续传点即终点
            tmp.rename(dest)
            return
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0)) + start
        mode = "ab" if start else "wb"
        done = start
        with open(tmp, mode) as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                done += len(chunk)
        if total and done != total:
            raise RuntimeError(f"size mismatch {done}/{total}")
    tmp.rename(dest)


def human(n: float) -> str:
    return f"{n/1e6:.1f}MB"


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    todo = list(REPOS) if which == "all" else [which]
    for name in todo:
        cfg = REPOS[name]
        files = [f for f in list_files(cfg["repo"])
                 if not f.startswith(".")
                 and (cfg["include"] is None or cfg["include"].match(f))]
        # 顶层散文件（如 cosine 统计）也放行 cosyvoice 全量；gptsovits 顶层跳过
        print(f"== {cfg['repo']} -> {cfg['dest'].name}（{len(files)} 个文件）==")
        t0, n = time.time(), 0
        for i, f in enumerate(files, 1):
            dest = cfg["dest"] / f
            try:
                fetch(cfg["repo"], f, dest)
                n += 1
                print(f"  [{i}/{len(files)}] {f} {human(dest.stat().st_size)}")
            except Exception as e:
                print(f"  [{i}/{len(files)}] FAIL {f}: {e}")
        print(f"== {name} 完成 {n}/{len(files)}，用时 {time.time()-t0:.0f}s ==")


if __name__ == "__main__":
    main()
