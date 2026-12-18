#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
E053 有真值评测（现代彩图 test split）：
  比较 raw（DDColor 原样）/ H（手调 best 预设，需先跑 stage_color 生成 *_color.jpg）/ R（learned refiner）
  指标：ab L1、ΔE_ab、CIEDE2000、中性高光假色（GT C*<4 & L>65 上的预测 C*）、彩色区彩度回收率、色相误差
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import cv2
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
    files = sorted(DATA.glob("*.npz"))
    made = []
    for f in files:
        out = GRAY / f"{f.stem}.png"
        if out.exists():
            made.append(out)
            continue
        d = np.load(f)
        l = d["L"].astype(np.float32) / 2.55
        lab = np.stack([l, np.zeros_like(l), np.zeros_like(l)], -1)
        rgb = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)
        bgr = (np.clip(rgb, 0, 1) * 255).round().astype(np.uint8)
        cv2.imencode(".png", bgr)[1].tofile(str(out))
        made.append(out)
    return made


def run_heuristic():
    imgs = make_gray_inputs()
    cmd = [sys.executable, str(ROOT / "pipeline" / "restore_photo.py"),
           *[str(p) for p in imgs], "--stage", "color", "--preset", "best",
           "--force", "--input-size", "512"]
    log = HERE / "test_heuristic.log"
    with open(log, "w", encoding="utf-8") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(ROOT))
    print("heuristic exit", r.returncode)
    ok = sum((GRAY / f"{f.stem}_color.jpg").exists() for f in sorted(DATA.glob("*.npz")))
    print("heuristic outputs", ok, "/", len(list(DATA.glob("*.npz"))))


def metrics_for(ab_pred, ab_gt, L_gt):
    """ab_pred/ab_gt: (2,512,512) float32; L_gt: 0..100"""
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
    neutral_hi = (C_g < 4) & (L_gt > 75)
    chroma = C_g > 15
    hue_p = np.arctan2(ab_pred[1], ab_pred[0])
    hue_g = np.arctan2(ab_gt[1], ab_gt[0])
    def hue_err(m):
        if m.sum() == 0:
            return float("nan")
        d = np.abs(hue_p[m] - hue_g[m])
        d = np.minimum(d, 2 * np.pi - d)
        return float(np.degrees(d).mean())
    return {
        "L1_ab": L1, "dE_ab": dE_ab, "de2000": de2000,
        "neutral_C": float(C_p[neutral].mean()) if neutral.sum() else float("nan"),
        "neutral_hi_C": float(C_p[neutral_hi].mean()) if neutral_hi.sum() else float("nan"),
        "neutral_frac": float(neutral.mean()),
        "chroma_recall": float(C_p[chroma].mean() / C_g[chroma].mean()) if chroma.sum() else float("nan"),
        "hue_err_deg": hue_err(chroma),
        "C_all": float(C_p.mean()),
    }


def main():
    files_all = sorted(DATA.glob("*.npz"))
    missing = [f for f in files_all if not (GRAY / f"{f.stem}_color.jpg").exists()]
    if missing:
        print("need heuristic for", len(missing), "files; running all", flush=True)
        make_gray_inputs()
        run_heuristic()

    import train as T
    ck = torch.load(HERE / "refiner_best.pt", map_location="cuda", weights_only=False)
    kind = ck.get("kind", "residual")
    if kind == "residual_H":
        # v4：H 底座增量修正，输入 5 通道 [L, ab_raw, conf, ab_H]
        model = T.Refiner(base=ck.get("base_ch", ck.get("base", 32)),
                          out_scale=ck.get("out_scale", 15.0), in_ch=6).cuda()
        model.load_state_dict(ck["state_dict"])
        model.eval()
    else:
        model = T.Refiner(base=ck.get("base", 32), out_scale=ck.get("out_scale", 15.0), kind=kind).cuda()
        model.load_state_dict(ck["state_dict"])
        model.eval()

    def predict_R(L8, ab_raw, conf, ab_h):
        """返回 (2,512,512)：按 ckpt 类型选择底座。"""
        x4 = torch.from_numpy(norm_input_np(L8, ab_raw, conf)).cuda()
        if kind == "residual_H":
            x5 = torch.cat([x4, torch.from_numpy((ab_h / 30.0))[None].cuda()], 1)
            return (ab_h + model(x5)[0].cpu().numpy()).astype(np.float32)
        return (ab_raw + model(x4)[0].cpu().numpy()).astype(np.float32)

    files = sorted(DATA.glob("*.npz"))
    rows = {}
    with torch.inference_mode():
        for f in files:
            d = np.load(f)
            L8 = d["L"].astype(np.float32)
            L = L8 / 2.55
            ab_raw = d["ab_raw"].astype(np.float32)
            conf = d["conf"].astype(np.float32)
            ab_gt = d["ab_gt"].astype(np.float32).transpose(2, 0, 1)
            p = GRAY / f"{f.stem}_color.jpg"
            H_img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
            lab_h = cv2.cvtColor((H_img / 255.0).astype(np.float32), cv2.COLOR_BGR2Lab)
            ab_h = lab_h[:, :, 1:3].transpose(2, 0, 1)
            ab_ref = predict_R(L8, ab_raw, conf, ab_h.astype(np.float32))
            rows[f.stem] = {
                "raw": metrics_for(ab_raw, ab_gt, L),
                "H": metrics_for(ab_h, ab_gt, L),
                "R": metrics_for(ab_ref, ab_gt, L),
            }
            if len(rows) % 20 == 0:
                print("eval", len(rows), "/", len(files), flush=True)

    keys = ["L1_ab", "dE_ab", "de2000", "neutral_C", "neutral_hi_C", "chroma_recall", "hue_err_deg", "C_all"]
    methods = ["raw", "H", "R"]
    summary = {}
    print(f"{'metric':16s}" + "".join(f"{m:>10s}" for m in methods) + "   R vs raw p   R vs H p")
    for k in keys:
        vals = {m: np.array([r[m][k] for r in rows.values()], float) for m in methods}
        ok = ~np.isnan(vals["raw"])
        line = f"{k:16s}" + "".join(f"{np.nanmean(vals[m]):10.3f}" for m in methods)
        p1 = wilcoxon(vals["R"][ok], vals["raw"][ok]).pvalue if ok.sum() > 5 else np.nan
        p2 = wilcoxon(vals["R"][ok], vals["H"][ok]).pvalue if ok.sum() > 5 else np.nan
        line += f"   {p1:10.2e} {p2:10.2e}"
        print(line)
        summary[k] = {m: float(np.nanmean(vals[m])) for m in methods} | {
            "median": {m: float(np.nanmedian(vals[m])) for m in methods},
            "p_R_vs_raw": float(p1), "p_R_vs_H": float(p2)}
    out = {"n": len(rows), "summary": summary, "per_image": rows}
    (HERE / "eval_gt.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved eval_gt.json n=", len(rows))


if __name__ == "__main__":
    main()
