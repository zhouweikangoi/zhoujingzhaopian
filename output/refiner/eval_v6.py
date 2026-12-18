#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
E053b (v6) 评估：多 checkpoint 双口径对比。
  口径 A：旧 104 张 test（v5_test_ids.json，与 v5 的 eval_gt_v5.json 同批 → 可直接对比）
  口径 B：扩样后全集 test
方法：raw（DDColor 原样）/ H（手调 best 底座）/ 各 checkpoint 的 R。
用法：
  python eval_v6.py --models v5=refiner_best.pt v6=refiner_v6.pt --out eval_v6.json
  可选 --only-ids v5_test_ids.json（只评口径 A）
H 输出依赖 test_gray/{stem}_color.jpg（run_h_all.py 产物）；缺失时补跑（不带 --force）。
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.stats import wilcoxon
from skimage.color import deltaE_ciede2000

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / "data" / "test"
GRAY = HERE / "test_gray"
sys.path.insert(0, str(HERE))


def norm_input_np(L, ab_raw, conf):
    xL = (L.astype(np.float32) - 127.5) / 127.5
    xa = ab_raw.astype(np.float32) / 30.0
    xc = (conf.astype(np.float32) / 10.0)[None]
    return np.concatenate([xL[None], xa, xc], 0)[None]


def make_gray_inputs():
    GRAY.mkdir(exist_ok=True)
    made = []
    for f in sorted(DATA.glob("*.npz")):
        out = GRAY / f"{f.stem}.png"
        if out.exists():
            continue
        d = np.load(f)
        l = d["L"].astype(np.float32) / 2.55
        lab = np.stack([l, np.zeros_like(l), np.zeros_like(l)], -1)
        rgb = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)
        bgr = (np.clip(rgb, 0, 1) * 255).round().astype(np.uint8)
        cv2.imencode(".png", bgr)[1].tofile(str(out))
        made.append(out)
    return made


def fill_missing_h():
    """只补缺失的 H 输出（不 --force，与 run_h_all.py 一致口径）。"""
    import train as T  # noqa: F401
    files = sorted(DATA.glob("*.npz"))
    make_gray_inputs()
    missing = [f for f in files if not (GRAY / f"{f.stem}_color.jpg").exists()]
    if not missing:
        return
    BATCH = 250
    for bi in range(0, len(missing), BATCH):
        batch = missing[bi:bi + BATCH]
        cmd = [sys.executable, str(ROOT / "pipeline" / "restore_photo.py"),
               *[str(GRAY / f"{f.stem}.png") for f in batch],
               "--stage", "color", "--preset", "best", "--input-size", "512"]
        log = HERE / "eval_v6_h.log"
        with open(log, "a", encoding="utf-8") as fh:
            r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=str(ROOT))
        print("fill H batch exit", r.returncode, flush=True)


def metrics_for(ab_pred, ab_gt, L_gt):
    da = ab_pred[0] - ab_gt[0]
    db = ab_pred[1] - ab_gt[1]
    L1 = float((np.abs(da) + np.abs(db)).mean() / 2)
    dE_ab = float(np.sqrt(da * da + db * db).mean())
    lab_p = np.stack([L_gt, ab_pred[0], ab_pred[1]], -1).astype(np.float32)
    lab_g = np.stack([L_gt, ab_gt[0], ab_gt[1]], -1).astype(np.float32)
    de2000 = float(deltaE_ciede2000(lab_g, lab_p).mean())
    C_p = np.sqrt(ab_pred[0] ** 2 + ab_pred[1] ** 2)
    C_g = np.sqrt(ab_gt[0] ** 2 + ab_gt[1] ** 2)
    neutral = (C_g < 4) & (L_gt > 65)
    chroma = C_g > 15
    hue_p = np.arctan2(ab_pred[1], ab_pred[0])
    hue_g = np.arctan2(ab_gt[1], ab_gt[0])
    d = np.abs(hue_p[chroma] - hue_g[chroma])
    d = np.minimum(d, 2 * np.pi - d)
    return {
        "L1_ab": L1, "dE_ab": dE_ab, "de2000": de2000,
        "neutral_C": float(C_p[neutral].mean()) if neutral.sum() else float("nan"),
        "chroma_recall": float(C_p[chroma].mean() / C_g[chroma].mean()) if chroma.sum() else float("nan"),
        "hue_err_deg": float(np.degrees(d).mean()) if chroma.sum() else float("nan"),
        "C_all": float(C_p.mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True,
                    help="name=ckpt.pt 多个；raw/H 自动包含")
    ap.add_argument("--out", default="eval_v6.json")
    ap.add_argument("--only-ids", default=None, help="只评指定 id 清单（口径 A）")
    args = ap.parse_args()
    import train as T

    fill_missing_h()

    models = {}
    ck_paths = {}
    for spec in args.models:
        name, ck = spec.split("=", 1)
        ck_paths[name] = ck
        c = torch.load(HERE / ck, map_location="cuda", weights_only=False)
        assert c.get("kind") == "residual_H", f"{ck} kind={c.get('kind')} 仅支持 residual_H"
        m = T.Refiner(base=c.get("base_ch", 32), out_scale=c.get("out_scale", 15.0), in_ch=6).cuda()
        m.load_state_dict(c["state_dict"])
        m.eval()
        models[name] = m
        print(f"loaded {name} <- {ck} base={c.get('base_ch')} epoch={c.get('epoch')} crit={c.get('val_crit'):.3f}", flush=True)

    only = set(json.load(open(HERE / args.only_ids, encoding="utf-8"))) if args.only_ids else None
    files = sorted(DATA.glob("*.npz"))
    if only:
        files = [f for f in files if f.stem in only]
    print("eval files:", len(files), flush=True)

    rows = {}
    with torch.inference_mode():
        for i, f in enumerate(files):
            d = np.load(f)
            L8 = d["L"].astype(np.float32)
            L = L8 / 2.55
            ab_raw = d["ab_raw"].astype(np.float32)
            conf = d["conf"].astype(np.float32)
            ab_gt = d["ab_gt"].astype(np.float32).transpose(2, 0, 1)
            p = GRAY / f"{f.stem}_color.jpg"
            H_img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
            lab_h = cv2.cvtColor((H_img / 255.0).astype(np.float32), cv2.COLOR_BGR2Lab)
            ab_h = lab_h[:, :, 1:3].transpose(2, 0, 1).astype(np.float32)
            x4 = torch.from_numpy(norm_input_np(L8, ab_raw, conf)).cuda()
            x6 = torch.cat([x4, torch.from_numpy(ab_h / 30.0)[None].cuda()], 1)
            row = {"raw": metrics_for(ab_raw, ab_gt, L), "H": metrics_for(ab_h, ab_gt, L)}
            for name, m in models.items():
                ab_r = (ab_h + m(x6)[0].cpu().numpy()).astype(np.float32)
                row[name] = metrics_for(ab_r, ab_gt, L)
            rows[f.stem] = row
            if (i + 1) % 25 == 0:
                print("eval", i + 1, "/", len(files), flush=True)

    keys = ["L1_ab", "dE_ab", "de2000", "neutral_C", "chroma_recall", "hue_err_deg", "C_all"]
    methods = ["raw", "H"] + list(models.keys())
    summary = {}
    print(f"\n{'metric':16s}" + "".join(f"{m:>9s}" for m in methods))
    for k in keys:
        vals = {m: np.array([r[m][k] for r in rows.values()], float) for m in methods}
        line = f"{k:16s}" + "".join(f"{np.nanmean(vals[m]):9.3f}" for m in methods)
        print(line)
        summary[k] = {m: float(np.nanmean(vals[m])) for m in methods} | {
            "median": {m: float(np.nanmedian(vals[m])) for m in methods}}
    # 显著性：各 R vs H、以及后一个模型 vs 前一个模型
    sig = {}
    r_names = list(models.keys())
    for k in ["L1_ab", "de2000", "neutral_C", "chroma_recall"]:
        sig[k] = {}
        for name in r_names:
            v = np.array([rows[s][name][k] for s in rows], float)
            vh = np.array([rows[s]["H"][k] for s in rows], float)
            ok = ~(np.isnan(v) | np.isnan(vh))
            sig[k][f"{name}_vs_H"] = float(wilcoxon(v[ok], vh[ok]).pvalue) if ok.sum() > 5 else None
        for a, b in zip(r_names, r_names[1:]):
            va = np.array([rows[s][a][k] for s in rows], float)
            vb = np.array([rows[s][b][k] for s in rows], float)
            ok = ~(np.isnan(va) | np.isnan(vb))
            sig[k][f"{b}_vs_{a}"] = float(wilcoxon(vb[ok], va[ok]).pvalue) if ok.sum() > 5 else None
    out = {"n": len(rows), "models": ck_paths,
           "summary": summary, "sig": sig, "per_image": rows}
    (HERE / args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", args.out, "n=", len(rows))


if __name__ == "__main__":
    main()
