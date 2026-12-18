#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
E053 数据抓取：从 Pexels 拉取彩色照片作为「有真值」的合成训练数据。

为什么用现代彩图：
  老照片没有彩色真值。工业界做法（DDColor 官方也是）是把彩图去色当灰度输入、
  原彩图当 GT。本实验额外对灰度图模拟老照片退化（褪色/模糊/噪声/JPEG），
  使 refiner 见到的输入分布接近历史黑白照；GT 仍是原彩图的 ab。

输出：output/refiner/raw/<id>.jpg + manifest.json
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "raw"
KEY = (ROOT / "pipeline" / "pexels_api.key").read_text(encoding="utf-8").strip()
API = "https://api.pexels.com/v1/search"

QUERIES = [
    ("old town street", 80),
    ("street market alley", 80),
    ("vintage city street", 80),
    ("old building facade", 80),
    ("architecture colonial building", 80),
    ("riverside skyline historic", 60),
    ("shop sign street", 60),
    ("tram street city", 40),
    ("portrait woman vintage", 80),
    ("portrait man face", 60),
    ("people walking street", 60),
    ("wooden door window old house", 60),
    ("sky clouds", 50),
    ("fabric texture cloth", 40),
    ("harbor boats", 40),
    ("church interior", 40),
    ("train station old", 40),
    ("landscape village field", 40),
]


def search(q, n, page=1):
    r = requests.get(API, headers={"Authorization": KEY},
                     params={"query": q, "per_page": min(n, 80), "page": page}, timeout=30)
    r.raise_for_status()
    return r.json().get("photos", [])


def download(url, dest):
    tries = 3
    for i in range(tries):
        try:
            with requests.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                tmp = dest.with_suffix(".part")
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
                tmp.rename(dest)
            return True
        except Exception as e:
            if i == tries - 1:
                print("FAIL", dest.name, str(e)[:80])
                return False
            time.sleep(2 * (i + 1))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    seen = {}
    for q, n in QUERIES:
        try:
            photos = search(q, n)
        except Exception as e:
            print("search fail", q, str(e)[:100])
            continue
        added = 0
        for p in photos:
            pid = str(p["id"])
            if pid in seen:
                continue
            if min(p.get("width", 0), p.get("height", 0)) < 800:
                continue
            seen[pid] = {
                "id": pid, "query": q, "w": p["width"], "h": p["height"],
                "photographer": p.get("photographer", ""),
                "page": p.get("url", ""),
                "src": p["src"].get("large") or p["src"].get("medium"),
            }
            added += 1
        print(f"{q:36s} +{added:3d}  total={len(seen)}")
        time.sleep(0.4)

    max_n = 1200
    items = list(seen.values())[:max_n]
    ok = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {}
        for it in items:
            dest = OUT / f"{it['id']}.jpg"
            if dest.exists() and dest.stat().st_size > 10_000:
                it["file"] = dest.name
                ok += 1
                continue
            futs[ex.submit(download, it["src"], dest)] = it
        for f in as_completed(futs):
            it = futs[f]
            if f.result():
                it["file"] = f"{it['id']}.jpg"
                ok += 1
    manifest = [it for it in items if it.get("file")]
    (Path(__file__).resolve().parent / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"downloaded {ok}/{len(items)} -> {OUT}")


if __name__ == "__main__":
    main()
