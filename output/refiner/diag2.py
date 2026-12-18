#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E053 诊断2：oracle 逐像素缩放的性能上界 + s* 目标分布"""
import glob
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load(split):
    fs = sorted(glob.glob(str(HERE / "data" / split / "*.npz")))
    out = []
    for f in fs:
        d = np.load(f)
        out.append((d["ab_raw"].astype("f4"), d["ab_gt"].astype("f4").transpose(2, 0, 1),
                    d["L"].astype("f4") / 2.55, d["conf"].astype("f4")))
    return out


def report(rows, name, pred_fn=None):
    l1 = de = neu = rec = 0.0
    n_neu = n_chr = 0
    for raw, gt, L, conf in rows:
        if pred_fn is None:
            ap, bp = raw[0], raw[1]
        else:
            ap, bp = pred_fn(raw, gt, L, conf)
        da = ap - gt[0]; db = bp - gt[1]
        l1 += (np.abs(da) + np.abs(db)).mean() / 2 / len(rows)
        de += np.sqrt(da ** 2 + db ** 2).mean() / len(rows)
        Cg = np.sqrt(gt[0] ** 2 + gt[1] ** 2)
        Cp = np.sqrt(ap ** 2 + bp ** 2)
        neutral = (Cg < 4) & (L > 65)
        chrom = Cg > 15
        neu += Cp[neutral].sum(); n_neu += neutral.sum()
        rec += Cp[chrom].sum(); n_chr += Cg[chrom].sum()
    print(f"{name:28s} L1={l1:6.3f} dE={de:6.3f} neutral_C={neu/n_neu:6.3f} recall={rec/n_chr:6.3f}")


rows_tr = load("train")
rows_te = load("test")

# s* 分布
for grp, cond in [("GT中性(Cg<4)", lambda Cg, L: (Cg < 4) & (L > 65)),
                  ("GT彩色(Cg>15)", lambda Cg, L: Cg > 15)]:
    ss = []
    for raw, gt, L, conf in rows_tr:
        C2 = raw[0] ** 2 + raw[1] ** 2 + 1e-3
        s = (raw[0] * gt[0] + raw[1] * gt[1]) / C2
        Cg = np.sqrt(gt[0] ** 2 + gt[1] ** 2)
        m = cond(Cg, L)
        ss.append(np.clip(s[m], 0, 1.5))
    ss = np.concatenate(ss)
    print(f"{grp:14s} s* median={np.median(ss):.3f} mean={ss.mean():.3f} "
          f"P(s<0.3)={np.mean(ss<0.3)*100:.1f}% P(s>0.7)={np.mean(ss>0.7)*100:.1f}%")

print("\n== test 上界 ==")
report(rows_te, "raw")
def oracle(raw, gt, L, conf):
    C2 = raw[0] ** 2 + raw[1] ** 2 + 1e-3
    s = np.clip((raw[0] * gt[0] + raw[1] * gt[1]) / C2, 0, 1.0)
    return raw[0] * s, raw[1] * s
report(rows_te, "oracle 逐像素 s*[0,1]", oracle)
def oracle12(raw, gt, L, conf):
    C2 = raw[0] ** 2 + raw[1] ** 2 + 1e-3
    s = np.clip((raw[0] * gt[0] + raw[1] * gt[1]) / C2, 0, 1.2)
    return raw[0] * s, raw[1] * s
report(rows_te, "oracle 逐像素 s*[0,1.2]", oracle12)
def lrule(raw, gt, L, conf):
    # 只看 L：L>70 压到 0.35，其余不变（非常粗暴的规则）
    C2 = raw[0] ** 2 + raw[1] ** 2 + 1e-3
    s = np.where(L > 70, 0.35, 1.0)
    return raw[0] * s, raw[1] * s
report(rows_te, "粗暴规则 L>70→s=0.35", lrule)
def lrule2(raw, gt, L, conf):
    s = np.clip(1.0 - 0.85 * np.clip((L - 55) / 30.0, 0, 1), 0.15, 1.0)
    return raw[0] * s, raw[1] * s
report(rows_te, "L斜坡 s=1→0.15(L55-85)", lrule2)
