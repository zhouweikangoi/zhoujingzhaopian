# -*- coding: utf-8 -*-
"""E052 统计：70 条件（10 照片 × 7 退化档）的配对检验 + 按原图聚类 bootstrap。"""
import json
from pathlib import Path
import numpy as np

OUT = Path(__file__).parent
rep = json.loads((OUT / "report.json").read_text(encoding="utf-8"))

CONDS = list(rep.keys())
PHOTOS = sorted({v["photo"] for v in rep.values()})
DEGRADES = ["orig", "blur12", "blur22", "jpeg22", "lowres50", "fade", "noise12"]

# (key, 中文, 方向: 'up'=越大越好 / 'down'=越小越好 / 'none'=无方向只报差)
KEYS = [
    ("skin_hue_disp", "肤色色相离散", "down"),
    ("skin_hue_err", "肤色偏离52°", "down"),
    ("C_high", "高光 C*（假色）", "down"),
    ("C_shadow", "暗部 C*（实色）", "up"),
    ("skin_C", "肤色 C*", "none"),
    ("skin_C_cv", "肤色 C* 均匀度", "down"),
    ("skin_lapvar", "皮肤纹理 lap_var", "none"),
    ("C_all", "全图 C*", "none"),
    ("lapvar", "全图 lap_var", "none"),
    ("colorfulness", "colorfulness", "none"),
    ("flip_dab_skin", "翻转肤色 Δab", "down"),
    ("flip_dab_all", "翻转全图 Δab", "down"),
]

from scipy.stats import wilcoxon

rng = np.random.default_rng(20261218)


def vals(k, side):
    return np.array([rep[c][side].get(k, np.nan) for c in CONDS], dtype=float)


def cluster_boot(x, n_boot=5000, stat=np.median):
    """按原图聚类重采样，返回统计量的 2.5/97.5 分位。"""
    if np.all(np.isnan(x)):
        return (float("nan"), float("nan"))
    per = {p: np.array([x[i] for i, c in enumerate(CONDS) if rep[c]["photo"] == p], dtype=float) for p in PHOTOS}
    per = {p: v[~np.isnan(v)] for p, v in per.items() if (~np.isnan(v)).any()}
    ps = list(per.keys())
    stats = []
    for _ in range(n_boot):
        pick = rng.choice(len(ps), len(ps), replace=True)
        s = np.concatenate([per[ps[i]] for i in pick])
        stats.append(stat(s))
    stats = np.array(stats)
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


print("=" * 78)
print("表1 总体（70 条件）：中位数、B-A、改善比例、按原图聚类 bootstrap 95%CI")
print("=" * 78)
hdr = f"{'指标':<16}{'A中位':>8}{'B中位':>8}{'Δ中位':>8}{'改善/70':>8}{'B优-A优':>9}{'Δ均值CI':>24}{'照片级p':>9}"
print(hdr)
rows = {}
for k, label, direction in KEYS:
    a, b = vals(k, "A"), vals(k, "B")
    ok = ~np.isnan(a) & ~np.isnan(b)
    a, b = a[ok], b[ok]
    d = b - a
    if direction == "down":
        better = int((d < 0).sum()); worse = int((d > 0).sum())
    elif direction == "up":
        better = int((d > 0).sum()); worse = int((d < 0).sum())
    else:
        better = worse = -1
    lo, hi = cluster_boot(d)
    # 照片级：每张照片 7 个退化档取中位，10 张原图配对 Wilcoxon
    per_a = np.array([np.nanmedian([rep[c]["A"].get(k, np.nan) for c in CONDS if rep[c]["photo"] == p]) for p in PHOTOS])
    per_b = np.array([np.nanmedian([rep[c]["B"].get(k, np.nan) for c in CONDS if rep[c]["photo"] == p]) for p in PHOTOS])
    m = ~np.isnan(per_a) & ~np.isnan(per_b)
    try:
        _, p = wilcoxon(per_a[m], per_b[m])
    except ValueError:
        p = float("nan")
    rows[k] = dict(label=label, direction=direction, A_med=float(np.median(a)), B_med=float(np.median(b)),
                   d_med=float(np.median(d)), d_mean=float(np.mean(d)), ci_lo=lo, ci_hi=hi,
                   n=int(ok.sum()), better=better, worse=worse, photo_p=float(p))
    bstr = f"{better}/{worse}" if better >= 0 else "—"
    print(f"{label:<16}{np.median(a):>8.3f}{np.median(b):>8.3f}{np.median(d):>+8.3f}{bstr:>9}"
          f"{(' [' + format(lo, '.3f') + ', ' + format(hi, '.3f') + ']'):>24}{p:>9.4f}")

print()
print("=" * 78)
print("表1b 多重比较校正（Holm，12 项指标，照片级 Wilcoxon n=10）")
print("=" * 78)
ps = {k: v["photo_p"] for k, v in rows.items() if not (isinstance(v["photo_p"], float) and np.isnan(v["photo_p"]))}
order_k = sorted(ps, key=lambda k: ps[k])
m = len(order_k)
run = 0.0
for i, k in enumerate(order_k):
    val = min(1.0, ps[k] * (m - i))
    run = max(run, val)
    rows[k]["photo_p_holm"] = round(run, 4)
    print(f"{rows[k]['label']:<16} p={ps[k]:.4f}  Holm={run:.4f}{'  *' if run < 0.05 else ''}")

print()
print("=" * 78)
print("表2 分层：每个退化档 10 张照片的中位差（Δ = B − A）与方向改善比例")
print("=" * 78)
for k, label, direction in KEYS:
    line = f"{label:<16}"
    for dg in DEGRADES:
        ds = []
        for p in PHOTOS:
            c = f"{p}__{dg}"
            av, bv = rep[c]["A"].get(k, np.nan), rep[c]["B"].get(k, np.nan)
            if not (np.isnan(av) or np.isnan(bv)):
                ds.append(bv - av)
        ds = np.array(ds)
        if direction in ("up", "down"):
            good = (ds > 0).sum() if direction == "up" else (ds < 0).sum()
            line += f" {np.median(ds):>+7.2f}({good}/10)"
        else:
            line += f" {np.median(ds):>+7.2f}       "
    print(line)

print()
print("=" * 78)
print("表3 人脸可检出性（A vs B 终图重新检测）与修复改动量")
print("=" * 78)
dA = np.array([rep[c]["faces_A"] for c in CONDS]); dB = np.array([rep[c]["faces_B"] for c in CONDS])
d_in = np.array([rep[c]["faces_in"] for c in CONDS])
print(f"检出脸数：输入 in 总 {d_in.sum()} / A 总 {dA.sum()} / B 总 {dB.sum()}；"
      f"B>A 的条件 {int((dB > dA).sum())}，B<A 的条件 {int((dB < dA).sum())}，B==A {int((dB == dA).sum())}")
cA = np.array([rep[c]["face_conf_A"] for c in CONDS]); cB = np.array([rep[c]["face_conf_B"] for c in CONDS])
m = (cA > 0) & (cB > 0)
print(f"最大脸置信度：A 中位 {np.median(cA[m]):.3f}，B 中位 {np.median(cB[m]):.3f}，"
      f"差中位 {np.median((cB - cA)[m]):+.3f}，B>A {int((cB[m] > cA[m]).sum())}/{m.sum()}")
per_p = []
for p in PHOTOS:
    idx = [i for i, c in enumerate(CONDS) if rep[c]["photo"] == p]
    per_p.append((dB[idx] - dA[idx]).mean())
print("按照片平均检出增量：", ", ".join(f"{p.split('_')[0]}{v:+.2f}" for p, v in zip(PHOTOS, per_p)))
rc = np.array([rep[c]["restore_change"]["pct_gt12"] for c in CONDS])
print(f"修复改动（>12 像素占比）：中位 {np.median(rc):.2f}%，min {rc.min():.2f}%，max {rc.max():.2f}%")
for dg in DEGRADES:
    v = np.array([rep[f"{p}__{dg}"]["restore_change"]["pct_gt12"] for p in PHOTOS])
    dm = np.array([rep[f"{p}__{dg}"]["diff_A_vs_B"]["mad"] for p in PHOTOS])
    print(f"  {dg:<9} restore_pct>12 中位 {np.median(v):5.2f}%   A-vs-B mad 中位 {np.median(dm):5.2f}")

(OUT / "stats.json").write_text(json.dumps(
    {"rows": rows, "faces": {"in": int(d_in.sum()), "A": int(dA.sum()), "B": int(dB.sum())}},
    ensure_ascii=False, indent=2), encoding="utf-8")
print("saved stats.json")
