#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E053 诊断：raw 的彩度缩放前沿 + 假色像素与真色像素的可分性特征"""
import glob
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
files = sorted(glob.glob(str(HERE / "data" / "test" / "*.npz")))

rows = []
for f in files:
    d = np.load(f)
    raw = d["ab_raw"].astype("f4")       # (2,512,512)
    gt = d["ab_gt"].astype("f4").transpose(2, 0, 1)
    conf = d["conf"].astype("f4")
    L = d["L"].astype("f4") / 2.55
    Cp = np.sqrt(raw[0] ** 2 + raw[1] ** 2)
    Cg = np.sqrt(gt[0] ** 2 + gt[1] ** 2)
    rows.append((Cp, Cg, conf, L, raw, gt))

print("n", len(rows))
# 1) 全局缩放前沿：ab_pred = k * raw
print("\n== 全局缩放 k·raw 的指标前沿 ==")
print(f"{'k':>5}{'L1_ab':>8}{'dE_ab':>8}{'neutral_C':>11}{'chroma_recall':>14}")
for k in [0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
    l1 = de = neu = rec = 0.0
    n_neu = n_chr = 0
    for Cp, Cg, conf, L, raw, gt in rows:
        ap = k * raw[0]; bp = k * raw[1]
        da = ap - gt[0]; db = bp - gt[1]
        l1 += (np.abs(da) + np.abs(db)).mean() / 2 / len(rows)
        de += np.sqrt(da ** 2 + db ** 2).mean() / len(rows)
        neutral = (Cg < 4) & (L > 65)
        chrom = Cg > 15
        Cpred = np.sqrt(ap ** 2 + bp ** 2)
        neu += Cpred[neutral].sum(); n_neu += neutral.sum()
        rec += Cpred[chrom].sum(); n_chr += Cg[chrom].sum()
    print(f"{k:5.1f}{l1:8.3f}{de:8.3f}{neu/n_neu:11.3f}{rec/n_chr:14.3f}")

# 2) 假色像素 vs 真色像素：raw 有彩度的区域里，哪些 GT 是中性、哪些是真彩
print("\n== 假色 vs 真彩（只看 raw C>8 的像素）特征对比 ==")
feats = {"raw_C": [], "conf": [], "L": [], "Lstd7": [], "Cg": [], "is_false": []}
import cv2
for Cp, Cg, conf, L, raw, gt in rows:
    m = Cp > 8
    if m.sum() < 100:
        continue
    l8 = np.clip(L * 2.55, 0, 255).astype(np.uint8)
    lstd = cv2.blur(l8.astype(np.float32) ** 2, (7, 7)) - cv2.blur(l8.astype(np.float32), (7, 7)) ** 2
    lstd = np.sqrt(np.maximum(lstd, 0))
    feats["raw_C"].append(Cp[m][:2000])
    feats["conf"].append(conf[m][:2000])
    feats["L"].append(L[m][:2000])
    feats["Lstd7"].append(lstd[m][:2000])
    feats["Cg"].append(Cg[m][:2000])
    feats["is_false"].append((Cg[m][:2000] < 4).astype(np.float32))
for k in feats:
    feats[k] = np.concatenate(feats[k])
false = feats["is_false"] > 0.5
print(f"raw C>8 的像素中 GT 中性占比 = {false.mean()*100:.1f}%")
for k in ["raw_C", "conf", "L", "Lstd7", "Cg"]:
    v = feats[k]
    print(f"{k:8s} false_mean={v[false].mean():8.3f}  true_mean={v[~false].mean():8.3f}  "
          f"auc~={0.5*(v[false].mean()-v[~false].mean())/(v.std()+1e-6):+.3f}")
