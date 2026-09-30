#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Wikimedia Commons 公有领域历史照片检索/下载器

用途：为正式素材（老照片/先烈/历史人物）寻找**授权干净**的版本。
只保留公有领域（PD）与宽松 CC 协议（CC0 / CC BY / CC BY-SA）的图片，
NC/ND 等受限协议一律拒绝并标注，满足竞赛"第三方资源授权情况清楚"。

用法：
    python pipeline/fetch_commons.py "Mao Zedong 1936" -n 6
    python pipeline/fetch_commons.py "Yan'an 1938" -n 6 --orientation landscape
    python pipeline/fetch_commons.py " Edgar Snow" --list   # 只列结果不下载

产出：
    assets/photos/commons/pd_<文件名>.jpg
    assets/photos/commons/manifest.json （标题/作者/协议/来源页/下载日期）
"""
import argparse
import datetime
import json
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT / "assets" / "photos" / "commons"
MANIFEST = OUT_DIR / "manifest.json"
API = "https://commons.wikimedia.org/w/api.php"
UA = {"User-Agent": "ZCodeHistoricalDemo/1.0 (educational competition project)"}

# 允许的协议关键词（LicenseShortName，Commons 常见：Public domain / PD-China / CC0 / CC BY / CC BY-SA / No restrictions）
ALLOW = re.compile(r"(public domain|^pd\b|pd[- ]|cc0|cc by(?![- ]?nc)(?![- ]?nd)|no restrictions)", re.I)
# 明确拒绝的受限协议（NC=禁商用 / ND=禁改编，以及含 "nd"/"nc" 词的干扰用词边界排除）
DENY = re.compile(r"(-nc|-nd|\bnc\b|\bnd\b)", re.I)


def is_allowed(license_name: str) -> bool:
    lic = license_name or ""
    return bool(ALLOW.search(lic)) and not DENY.search(lic)


def api(params: dict) -> dict:
    params.setdefault("format", "json")
    url = API + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers=UA)
    return json.loads(urllib.request.urlopen(req, timeout=25).read())


def search(query: str, n: int) -> list[str]:
    d = api({"action": "query", "list": "search", "srsearch": query,
             "srnamespace": "6", "srlimit": str(min(n * 4, 50))})
    titles = [r["title"] for r in d["query"]["search"]
              if r["title"].lower().endswith((".jpg", ".jpeg", ".png"))]
    return titles[:n]


def info(titles: list[str]) -> list[dict]:
    out = []
    for i in range(0, len(titles), 10):
        chunk = titles[i:i + 10]
        d = api({"action": "query", "titles": "|".join(chunk),
                 "prop": "imageinfo", "iiprop": "url|extmetadata|size",
                 "iiurlwidth": "1600"})
        for page in d["query"]["pages"].values():
            if "imageinfo" not in page:
                continue
            ii = page["imageinfo"][0]
            meta = ii.get("extmetadata", {})
            lic = meta.get("LicenseShortName", {}).get("value", "")
            artist = re.sub(r"<[^>]+>", "", meta.get("Artist", {}).get("value", "")).strip()
            date = meta.get("DateTimeOriginal", {}).get("value", "")[:40]
            out.append({
                "title": page["title"],
                "license": lic,
                "artist": artist,
                "date": date,
                "width": ii.get("width"),
                "url": ii.get("thumburl") or ii.get("url"),
                "page": "https://commons.wikimedia.org/wiki/" + urllib.parse.quote(page["title"].replace(" ", "_")),
            })
    return out


def slugify(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name)[:50].strip("_") or "img"


def download(url: str, dest: Path, tries: int = 4) -> None:
    """Commons 对连续请求限流（429），带间隔与退避重试"""
    import time
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            dest.write_bytes(urllib.request.urlopen(req, timeout=60).read())
            return
        except urllib.error.HTTPError as e:
            if e.code == 429 and i < tries - 1:
                time.sleep(8 * (i + 1))  # 8s -> 16s -> 24s
                continue
            raise
        finally:
            time.sleep(2.5)  # 每次请求间隔，礼貌抓取


def main() -> None:
    ap = argparse.ArgumentParser(description="Commons 公有领域历史照片检索")
    ap.add_argument("query", help="检索词（英文效果最好，如 'Mao Zedong 1936'）")
    ap.add_argument("-n", "--num", type=int, default=6)
    ap.add_argument("--list", action="store_true", help="仅列出结果与协议，不下载")
    args = ap.parse_args()

    titles = search(args.query, args.num)
    if not titles:
        sys.exit(f"无结果：{args.query}")
    results = info(titles)

    ok = [r for r in results if is_allowed(r["license"])]

    print(f"\n检索词: {args.query}")
    for r in results:
        flag = "可下" if is_allowed(r["license"]) else "拒绝"
        print(f"  [{flag}] {r['license']:<24} {r['title'][:66]}")

    if args.list:
        return

    manifest = {"entries": []}
    if MANIFEST.exists():
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    have = {e["commons_title"] for e in manifest["entries"]}
    today = datetime.date.today().isoformat()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    got = 0
    for r in ok:
        if r["title"] in have or not r["url"]:
            continue
        import hashlib
        fname = ("pd_" + slugify(r["title"].split(":", 1)[-1]) + "_"
                 + hashlib.md5(r["title"].encode()).hexdigest()[:6] + ".jpg")
        dest = OUT_DIR / fname
        try:
            download(r["url"], dest)
        except Exception as e:
            print(f"  [下载失败] {r['title'][:60]}: {e}")
            continue
        manifest["entries"].append({
            "commons_title": r["title"], "file": f"assets/photos/commons/{fname}",
            "license": r["license"], "artist": r["artist"], "original_date": r["date"],
            "source_page": r["page"], "query": args.query, "downloaded_at": today,
            "note": "Wikimedia Commons 公有领域/宽松CC，来源页已存档",
        })
        got += 1
        print(f"  [入库] {fname}  ({r['license']}, {r['artist'][:30]})")

    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n完成：新增 {got} 张，库内共 {len(manifest['entries'])} 张 -> {MANIFEST}")


if __name__ == "__main__":
    main()
