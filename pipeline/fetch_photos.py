#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Pexels 图片抓取器 —— 项目测试/配图素材统一入口

功能：
    按关键词搜索 Pexels 并下载到 assets/photos/pexels/，
    同时把摄影师、来源页、下载日期写入 manifest.json（授权留档）。

Pexels License 要点（详见 docs/授权要点清单.md）：
    免费商用、无需署名；但不得原样转售、不得暗示背书；
    我们仍统一记录来源，便于参赛材料与致谢。

用法：
    python pipeline/fetch_photos.py "old town street china" -n 6
    python pipeline/fetch_photos.py "hutong beijing" -n 4 --orientation landscape
    python pipeline/fetch_photos.py "old man portrait" -n 3 --orientation portrait

API key 读取顺序：环境变量 PEXELS_API_KEY > pipeline/pexels_api.key
（key 只放本地，勿提交/外传；若已泄露请在 Pexels 账户设置中重置）
"""
import argparse
import json
import os
import re
import sys
import datetime
from pathlib import Path

import requests

PROJECT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT / "assets" / "photos" / "pexels"
MANIFEST = OUT_DIR / "manifest.json"
API_SEARCH = "https://api.pexels.com/v1/search"

# Pexels 允许的最大尺寸档位；large2x≈1880px，渲染 1080p 够用且省带宽
SIZE_KEY = "large2x"


def load_key() -> str:
    key = os.environ.get("PEXELS_API_KEY", "").strip()
    if key:
        return key
    keyfile = Path(__file__).resolve().parent / "pexels_api.key"
    if keyfile.exists():
        key = keyfile.read_text(encoding="utf-8").strip()
        if key:
            return key
    sys.exit("未找到 API key：请设置环境变量 PEXELS_API_KEY 或创建 pipeline/pexels_api.key")


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40] or "photo"


def fetch(query: str, n: int, orientation: str | None, color: str | None, per_query_page: int = 1) -> list[dict]:
    key = load_key()
    params = {"query": query, "per_page": min(n, 80), "page": per_query_page}
    if orientation:
        params["orientation"] = orientation
    if color:
        params["color"] = color
    r = requests.get(API_SEARCH, headers={"Authorization": key}, params=params, timeout=30)
    r.raise_for_status()
    return r.json().get("photos", [])


def download(url: str, dest: Path) -> None:
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
        tmp.rename(dest)


def main() -> None:
    ap = argparse.ArgumentParser(description="按关键词从 Pexels 抓取测试/配图素材")
    ap.add_argument("query", help="搜索关键词（支持中英文，如 'old town street china' / '胡同'）")
    ap.add_argument("-n", "--num", type=int, default=5, help="下载张数（默认 5）")
    ap.add_argument("--orientation", choices=["landscape", "portrait", "square"], default=None)
    ap.add_argument("--color", choices=["red", "orange", "yellow", "green", "turquoise",
                                        "blue", "violet", "pink", "brown", "black", "gray", "white"],
                    default=None, help="主色调筛选（如 black 出黑白感照片）")
    ap.add_argument("--start-page", type=int, default=1, help="结果页码（默认 1）")
    args = ap.parse_args()

    photos = fetch(args.query, args.num, args.orientation, args.color, args.start_page)
    if not photos:
        sys.exit(f"无结果：{args.query}")
    photos = photos[: args.num]

    manifest = {"entries": []}
    if MANIFEST.exists():
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    have = {e["pexels_id"] for e in manifest["entries"]}

    today = datetime.date.today().isoformat()
    got = 0
    for p in photos:
        pid = p["id"]
        if pid in have:
            print(f"[跳过] #{pid} 已在库")
            continue
        fname = f"pexels_{pid}_{slugify(p.get('alt', '') or 'photo')}.jpg"
        dest = OUT_DIR / fname
        try:
            download(p["src"][SIZE_KEY], dest)
        except Exception as e:
            print(f"[失败] #{pid}: {e}")
            continue
        manifest["entries"].append({
            "pexels_id": pid,
            "file": str(dest.relative_to(PROJECT)).replace("\\", "/"),
            "photographer": p.get("photographer", ""),
            "photographer_url": p.get("photographer_url", ""),
            "pexels_page": p.get("url", ""),
            "alt": p.get("alt", ""),
            "size": SIZE_KEY,
            "query": args.query,
            "license": "Pexels License（免费商用、无需署名；已记录来源备查）",
            "downloaded_at": today,
        })
        got += 1
        print(f"[入库] #{pid} {fname}  by {p.get('photographer','?')}")

    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n完成：新增 {got} 张，库内共 {len(manifest['entries'])} 张 -> {MANIFEST}")


if __name__ == "__main__":
    main()
