# -*- coding: utf-8 -*-
"""E052 出图：森林图（效应量 + CI）、退化分层热图、改动量-效应散点。"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

OUT = Path(__file__).parent
rep = json.loads((OUT / "report.json").read_text(encoding="utf-8"))
st = json.loads((OUT / "stats.json").read_text(encoding="utf-8"))
CONDS = list(rep.keys())
PHOTOS = sorted({v["photo"] for v in rep.values()})
DEGRADES = ["orig", "blur12", "blur22", "jpeg22", "lowres50", "fade", "noise12"]
DEG_CN = {"orig": "原图", "blur12": "轻模糊", "blur22": "中模糊", "jpeg22": "JPEG-22",
          "lowres50": "低清50%", "fade": "褪色", "noise12": "噪声12"}

for f in ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhbd.ttc"]:
    try:
        font_manager.fontManager.addfont(f)
    except Exception:
        pass
plt.rcParams["font.family"] = "Microsoft YaHei"
plt.rcParams["axes.unicode_minus"] = False

# ---------- 图 1：森林图（统一方向：>0 表示 B 更好；双面板应对量纲） ----------
left_keys = ["flip_dab_all", "flip_dab_skin", "skin_hue_disp", "skin_hue_err", "C_high",
             "C_shadow", "skin_C_cv"]
right_keys = ["skin_C", "skin_lapvar", "lapvar", "C_all", "colorfulness"]
sign = {"skin_hue_disp": -1, "skin_hue_err": -1, "C_high": -1, "C_shadow": 1,
        "skin_C": -1, "skin_C_cv": -1, "skin_lapvar": -1, "lapvar": -1,
        "flip_dab_skin": -1, "flip_dab_all": -1, "C_all": -1, "colorfulness": -1}
grey_keys = {"skin_C", "skin_lapvar", "lapvar", "C_all", "colorfulness"}

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.8), dpi=180,
                              gridspec_kw={"width_ratios": [2.5, 1]}, sharey=False)
for a, keys, w in ((ax, left_keys, 0), (ax2, right_keys, 1)):
    for i, k in enumerate(keys):
        r = st["rows"][k]
        sg = sign[k] if w == 0 else 1.0
        d = r["d_med"] * sg
        lo, hi = r["ci_lo"] * sg, r["ci_hi"] * sg
        col = "#8B97A8" if k in grey_keys else ("#1E4FA8" if (hi < 0 or lo > 0) else "#3D7BD9")
        a.plot([lo, hi], [i, i], color=col, lw=1.9, solid_capstyle="round")
        a.plot(d, i, "o", color=col, ms=4.6)
        if w == 0:
            if r["better"] >= 0:
                a.text(2.0, i, f"{r['better']}/{r['n']}", va="center", fontsize=7.5, color="#4A5568")
    a.axvline(0, color="#D9534F", lw=1, ls="--", alpha=0.8)
    a.set_yticks(range(len(keys)))
    a.set_yticklabels([st["rows"][k]["label"] for k in keys], fontsize=8.5)
    a.tick_params(axis="x", labelsize=7.5)
    a.grid(axis="x", alpha=0.25)
    for sp in ["top", "right"]:
        a.spines[sp].set_visible(False)
    a.invert_yaxis()
ax.set_xlim(-2.1, 2.55)
ax.set_xlabel("B − A 中位差（已按方向统一：>0 = 先修复更好）", fontsize=8)
ax.text(2.0, -0.75, "B优/70", fontsize=7.5, color="#4A5568")
ax.set_title("E052：方向性指标（中位差 + 按原图聚类 bootstrap 95% CI）", fontsize=9.5, loc="left")
ax2.set_title("无好坏方向的指标（原值 B − A）", fontsize=9)
ax2.set_xlabel("B − A 中位差", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "forest.png")
plt.close(fig)

# ---------- 图 2：分层热图（改善条件数 / 10） ----------
keys2 = ["skin_hue_disp", "skin_hue_err", "C_high", "C_shadow", "flip_dab_skin", "flip_dab_all"]
lbl2 = [st["rows"][k]["label"] for k in keys2]
dirs = {k: st["rows"][k]["direction"] for k in keys2}
mat = np.zeros((len(keys2), len(DEGRADES)))
nt = np.zeros_like(mat, dtype=int)
for i, k in enumerate(keys2):
    for j, dg in enumerate(DEGRADES):
        ds = []
        for p in PHOTOS:
            c = f"{p}__{dg}"
            a, b = rep[c]["A"].get(k), rep[c]["B"].get(k)
            if a is not None and b is not None and not (np.isnan(a) or np.isnan(b)):
                ds.append(b - a)
        ds = np.array(ds)
        good = (ds > 0).sum() if dirs[k] == "up" else (ds < 0).sum()
        mat[i, j] = good / 10.0
        nt[i, j] = good

fig, ax = plt.subplots(figsize=(8.2, 3.9), dpi=180)
im = ax.imshow(mat, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(len(DEGRADES)))
ax.set_xticklabels([DEG_CN[d] for d in DEGRADES], fontsize=8.5)
ax.set_yticks(range(len(keys2)))
ax.set_yticklabels(lbl2, fontsize=8.5)
for i in range(len(keys2)):
    for j in range(len(DEGRADES)):
        ax.text(j, i, f"{nt[i, j]}/10", ha="center", va="center", fontsize=8, color="#1A2230")
ax.set_title("E052 退化分层：每档 10 张照片中 B 胜过 A 的张数（绿=修复更好，红=更差）", fontsize=10)
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015)
cb.set_label("B 更优比例", fontsize=8)
cb.ax.tick_params(labelsize=7)
fig.tight_layout()
fig.savefig(OUT / "degrade_heatmap.png")
plt.close(fig)

# ---------- 图 3：修复改动量 vs 肤色离散改善（散点） ----------
x = np.array([rep[c]["restore_change"]["pct_gt12"] for c in CONDS])
y = np.array([rep[c]["B"].get("skin_hue_disp", np.nan) - rep[c]["A"].get("skin_hue_disp", np.nan) for c in CONDS])
ok = ~np.isnan(y)
r = np.corrcoef(x[ok], y[ok])[0, 1]
print("corr(restore_pct>12, Δskin_hue_disp) =", round(float(r), 3), "n=", int(ok.sum()))
fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=180)
ax.scatter(x[ok], y[ok], s=16, color="#1E4FA8", alpha=0.65)
ax.axhline(0, color="#D9534F", lw=1, ls="--", alpha=0.8)
ax.set_xlabel("修复改动量（原图 vs 修复图，像素差 >12 的占比 %）", fontsize=8.5)
ax.set_ylabel("肤色色相离散 Δ（B − A，负=改善）", fontsize=8.5)
ax.set_title(f"E052：修复改得越多，肤色越集中吗？（r = {r:.2f}，n = {int(ok.sum())}）", fontsize=9.5)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "restore_vs_effect.png")
plt.close(fig)
print("saved figures")
