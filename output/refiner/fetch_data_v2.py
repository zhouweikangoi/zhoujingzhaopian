#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
E053b (v6) 数据扩抓：1060 → 目标 3000 张。
在 fetch_data.py 基础上：
  - query 列表扩展到 ~48 个场景（人物/街景/建筑/自然/静物/室内/交通…）
  - 合并旧 manifest.json（已有图跳过下载，仍计入总量与 manifest）
  - max_n 3000
输出：raw/<id>.jpg + manifest.json（全量覆盖）
"""
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "raw"
KEY = (ROOT / "pipeline" / "pexels_api.key").read_text(encoding="utf-8").strip()
API = "https://api.pexels.com/v1/search"

OLD_QUERIES = [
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

NEW_QUERIES = [
    ("portrait child smiling", 80),
    ("portrait elderly man", 80),
    ("portrait woman face closeup", 80),
    ("wedding couple ceremony", 60),
    ("family gathering dinner", 60),
    ("food dish table", 80),
    ("coffee shop interior", 60),
    ("vintage car street", 60),
    ("bicycle city street", 60),
    ("mountain landscape valley", 80),
    ("ocean beach sunset", 80),
    ("forest path trees", 60),
    ("snow winter village", 60),
    ("flowers garden bloom", 60),
    ("cat pet animal", 60),
    ("dog pet animal", 60),
    ("city night lights street", 60),
    ("factory industrial workers", 40),
    ("library books shelves", 40),
    ("music instrument musician", 60),
    ("bridge river old", 60),
    ("lighthouse coast cliff", 40),
    ("castle europe architecture", 60),
    ("temple asia architecture", 60),
    ("lantern festival night", 40),
    ("train railway platform", 60),
    ("farm countryside harvest", 60),
    ("vegetable market stall", 60),
    ("barber shop interior", 40),
    ("hotel lobby interior", 40),
    ("staircase architecture old", 40),
    ("clock tower city", 40),
    ("statue monument square", 40),
    ("park bench autumn leaves", 60),
    ("rain umbrella street people", 60),
    ("classroom school children", 40),
    ("theater stage performance", 40),
    ("airplane airport terminal", 40),
    ("desert dunes sand", 40),
    ("waterfall river rocks", 40),
    ("brick wall texture old", 40),
    ("window light interior room", 40),
    ("market vendor fruit", 60),
    ("fisherman boat sea", 40),
    ("goldfish bowl still life", 30),
    ("teapot cup still life", 40),
]

ALL_QUERIES = OLD_QUERIES + NEW_QUERIES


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
                print("FAIL", dest.name, str(e)[:80], flush=True)
                return False
            time.sleep(2 * (i + 1))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mf_path = Path(__file__).resolve().parent / "manifest.json"
    seen = {}
    if mf_path.exists():
        for it in json.loads(mf_path.read_text(encoding="utf-8")):
            seen[it["id"]] = it
    old_n = len(seen)
    print(f"existing manifest items: {old_n}", flush=True)

    for q, n in ALL_QUERIES:
        try:
            photos = search(q, n)
        except Exception as e:
            print("search fail", q, str(e)[:100], flush=True)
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
        print(f"{q:36s} +{added:3d}  total={len(seen)}", flush=True)
        time.sleep(0.4)
        if len(seen) >= 3200:
            print("reach 3200 cap, stop searching", flush=True)
            break

    max_n = 3000
    items = list(seen.values())[:max_n]
    ok = 0
    todo_cnt = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {}
        for it in items:
            dest = OUT / f"{it['id']}.jpg"
            if dest.exists() and dest.stat().st_size > 10_000:
                it["file"] = dest.name
                ok += 1
                continue
            todo_cnt += 1
            futs[ex.submit(download, it["src"], dest)] = it
        print(f"to download: {todo_cnt}", flush=True)
        done = 0
        for f in as_completed(futs):
            it = futs[f]
            if f.result():
                it["file"] = f"{it['id']}.jpg"
                ok += 1
            done += 1
            if done % 100 == 0:
                print(f"downloaded {done}/{todo_cnt}", flush=True)
    manifest = [it for it in items if it.get("file")]
    mf_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"downloaded ok {ok}/{len(items)} (new {ok - (len(items) - todo_cnt)}) -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
