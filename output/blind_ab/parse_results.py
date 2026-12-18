#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""盲评结果码解析与统计。
输入：若干结果码（'AB1' + N 个 L/R/N），命令行传入或 results.json（{"rater名": 码}）。
统计：
  - 逐对票数（A/B/N），总体与分组（blur 组 vs 非 blur 组）
  - 忽略"差不多"后的 B 被偏好率 + 二项检验（H0: 50%）
  - 符号检验同样对 A
用法：
  python parse_results.py AB1LNRN... AB1NNR...    # 直接传码
  python parse_results.py results.json            # 或传 json
映射依赖同目录 pairs.json。"""
import json
import sys
from pathlib import Path

from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent


def load_pairs():
    return json.loads((HERE / "pairs.json").read_text(encoding="utf-8"))


def decode(code, pairs):
    code = code.strip().upper().replace(" ", "")
    assert code.startswith("AB1"), f"结果码格式错误: {code[:12]}"
    body = code[3:]
    assert len(body) == len(pairs), f"长度不符: 期望 {len(pairs)}, 得到 {len(body)}"
    out = {}
    for i, ch in enumerate(body):
        assert ch in "LRN", f"非法字符 {ch}"
        p = pairs[i]
        out[p["cond"]] = ("A" if p["left_is"] == "L" else "B") if ch == "L" else \
                         ("B" if p["left_is"] == "L" else "A") if ch == "R" else "N"
    return out


def tally(votes_by_cond, pairs):
    """votes_by_cond: {cond: [A/B/N, ...多个评分人]}"""
    rows = []
    for p in pairs:
        vs = votes_by_cond.get(p["cond"], [])
        a = vs.count("A"); b = vs.count("B"); n = vs.count("N")
        rows.append({"cond": p["cond"], "degrade": p["degrade"], "faces": p["faces_in"],
                     "A": a, "B": b, "N": n, "votes": len(vs)})
    return rows


def group_stats(rows, pairs, key):
    blur_set = {p["cond"] for p in pairs if "blur" in p["degrade"]}
    sel = [r for r in rows if (r["cond"] in blur_set) == key]
    a = sum(r["A"] for r in sel); b = sum(r["B"] for r in sel); n = sum(r["N"] for r in sel)
    return {"A": a, "B": b, "N": n}


def main():
    pairs = load_pairs()
    codes = {}
    args = sys.argv[1:]
    if args and args[0].endswith(".json"):
        codes = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    else:
        for i, c in enumerate(args):
            codes[f"rater{i + 1}"] = c
    if not codes:
        print(__doc__)
        return

    votes = {p["cond"]: [] for p in pairs}
    for rater, code in codes.items():
        for cond, v in decode(code, pairs).items():
            votes[cond].append(v)
    rows = tally(votes, pairs)

    print(f"评分人 {len(codes)} 名，条件 {len(pairs)} 组\n")
    print(f"{'条件':34s} {'A直上':>5s} {'B修后':>5s} {'差不多':>5s}")
    for r in rows:
        print(f"{r['cond']:34s} {r['A']:>5d} {r['B']:>5d} {r['N']:>5d}")

    for name, key in (("blur 组（修复作用预期可见）", True), ("非 blur 组（差异小）", False)):
        g = group_stats(rows, pairs, key)
        dec = g["A"] + g["B"]
        if dec:
            p = binomtest(g["B"], dec, 0.5).pvalue
            print(f"\n{name}: A {g['A']} / B {g['B']} / N {g['N']} → B 偏好率 {g['B'] / dec:.1%}（二项检验 p={p:.3f}）")
        else:
            print(f"\n{name}: 无有效票")

    tot_a = sum(r["A"] for r in rows); tot_b = sum(r["B"] for r in rows); tot_n = sum(r["N"] for r in rows)
    dec = tot_a + tot_b
    if dec:
        p = binomtest(tot_b, dec, 0.5).pvalue
        print(f"\n总体: A {tot_a} / B {tot_b} / N {tot_n} → B 偏好率 {tot_b / dec:.1%}（二项检验 p={p:.3f}）")
        print("解读：p<0.05 且 B 高 → 盲评下修复版被显著偏好；p>0.05 → 评分人无法区分（或无稳定偏好）。")
    (HERE / "parsed_votes.json").write_text(json.dumps(
        {"codes": codes, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nsaved parsed_votes.json")


if __name__ == "__main__":
    main()
