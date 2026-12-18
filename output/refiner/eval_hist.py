#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
E053 历史黑白照无参考评测（10 张 E052 素材）：
  比较 raw（DDColor 原样）/ H（手调 best 预设，复用 E052 A 组产物）/ R（learned refiner）
  指标：C_all、C_high(L>175)、C_shadow(L<80)、colorfulness、皮肤指标、翻转稳定性
  另出 4 栏视觉对照图：原图 | raw | H | R
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AB3 = ROOT / "output" / "order_ab3"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "third_party" / "DDColor"))
sys.path.insert(0, str(ROOT / "pipeline"))

from ddcolor import DDColor, build_ddcolor_model  # noqa: E402
from restore_photo import _FaceParser  # noqa: E402

SKIN_HUE_PRIOR = 52.0


def rd(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def wr(p, img):
    p.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    assert ok
    buf.tofile(str(p))


def gray_rgb_512(img):
    x = cv2.resize((img / 255.0).astype(np.float32), (512, 512))
    l = cv2.cvtColor(x, cv2.COLOR_BGR2Lab)[:, :, :1]
    return cv2.cvtColor(np.concatenate((l, np.zeros_like(l), np.zeros_like(l)), -1),
                        cv2.COLOR_LAB2RGB)


def ab_chroma(img):
    lab = cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    L = lab[:, :, 0] * 2.55
    return L, lab[:, :, 1], lab[:, :, 2]


def colorfulness(img):
    B, G, R = cv2.split(img.astype(np.float32))
    rg, yb = np.abs(R - G), np.abs(0.5 * (R + G) - B)
    return float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))


def metrics(img, skin, img_flipback):
    L, a, b = ab_chroma(img)
    C = np.sqrt(a * a + b * b)
    h = np.degrees(np.arctan2(b, a)) % 360.0
    out = {
        "C_all": round(float(C.mean()), 2),
        "C_high": round(float(C[L > 175].mean()), 2),
        "C_shadow": round(float(C[L < 80].mean()), 2),
        "colorfulness": round(colorfulness(img), 2),
        "lapvar": round(float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()), 1),
    }
    Lf, af, bf = ab_chroma(img_flipback)
    out["flip_dab_all"] = round(float(np.sqrt((a - af) ** 2 + (b - bf) ** 2).mean()), 2)
    m = skin > 0.5
    if m.sum() >= 50:
        cm, hm = C[m], h[m]
        mean_h = (np.degrees(np.arctan2(np.sin(np.radians(hm)).mean(),
                                        np.cos(np.radians(hm)).mean())) % 360.0)
        disp = float(np.degrees(np.sqrt(-2 * np.log(np.clip(
            np.hypot(np.cos(np.radians(hm)).mean(), np.sin(np.radians(hm)).mean()), 1e-6, 1.0)))))
        out.update({
            "skin_C": round(float(cm.mean()), 2),
            "skin_hue_deg": round(float(mean_h), 1),
            "skin_hue_err": round(abs((mean_h - SKIN_HUE_PRIOR + 180) % 360 - 180), 1),
            "skin_hue_disp": round(disp, 1),
            "flip_dab_skin": round(float(np.sqrt((a[m] - af[m]) ** 2 + (b[m] - bf[m]) ** 2).mean()), 2),
        })
    return out


def to_img(orig_bgr, ab_512):
    """把 512 的 ab 上采样回原尺寸，与原图 L 合成 BGR 图像"""
    h, w = orig_bgr.shape[:2]
    ab = F.interpolate(torch.from_numpy(ab_512)[None], size=(h, w), mode="bilinear",
                       align_corners=False)[0].numpy().transpose(1, 2, 0)
    lab0 = cv2.cvtColor((orig_bgr / 255.0).astype(np.float32), cv2.COLOR_BGR2Lab)
    lab = np.concatenate([lab0[:, :, :1], ab], -1)
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return (np.clip(out, 0, 1) * 255).round().astype(np.uint8)


def main():
    import train as T
    ck = torch.load(HERE / "refiner_best.pt", map_location="cuda", weights_only=False)
    kind = ck.get("kind", "residual")
    if kind == "residual_H":
        model = T.Refiner(base=ck.get("base_ch", ck.get("base", 32)), out_scale=ck.get("out_scale", 15.0), in_ch=6).cuda()
    else:
        model = T.Refiner(base=ck.get("base", 32), out_scale=ck.get("out_scale", 15.0), kind=kind).cuda()
    model.load_state_dict(ck["state_dict"])
    model.eval()
    device = torch.device("cuda")
    dd = build_ddcolor_model(DDColor, model_path=str(ROOT / "models" / "ddcolor" / "ddcolor_modelscope.bin"),
                             input_size=512, model_size="large", device=device)
    dd.eval()
    parser = _FaceParser(ROOT / "gfpgan" / "weights", device)

    stems = [p.stem for p in sorted((AB3 / "orig").glob("*.jpg"))]
    rep = {}
    outdir = HERE / "hist_out"
    for stem in stems:
        orig = rd(AB3 / "orig" / f"{stem}.jpg")
        H = rd(AB3 / "direct" / f"{stem}__orig_color.jpg")
        Hf = rd(AB3 / "direct_flip" / f"{stem}__orig_color.jpg")
        g = gray_rgb_512(orig)
        t = torch.from_numpy(g.transpose(2, 0, 1)).float().unsqueeze(0).cuda()
        with torch.inference_mode():
            a1 = dd(t)[0].float().cpu()
            a2 = torch.flip(dd(torch.flip(t, [3]))[0].float().cpu(), [2])
            conf = (a1 - a2).abs().mean(0)
            ab_raw = a1.numpy()
            ab_flip = a2.numpy()
            L8 = (cv2.cvtColor((orig / 255.0).astype(np.float32), cv2.COLOR_BGR2Lab)[:, :, 0] * 2.55)
            # refiner 输入需要 L 的 512 版本（训练时的 L 是 512 输入）
            L512 = cv2.resize(np.clip(L8, 0, 255), (512, 512)).astype(np.uint8)
            if kind == "residual_H":
                # H 底座：把完整管线的 H 输出缩到 512 提取 ab
                H512 = cv2.resize(H, (512, 512))
                lab_h512 = cv2.cvtColor(H512.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
                ab_H512 = lab_h512[:, :, 1:3].transpose(2, 0, 1).astype(np.float32)
                x = torch.from_numpy(T.norm_input5(L512[None], ab_raw[None], conf.numpy()[None],
                                                   ab_H512[None]).astype(np.float32)).cuda()
                ab_R = ab_H512 + model(x)[0].cpu().numpy()
                Hf512 = cv2.resize(Hf, (512, 512))
                lab_hf512 = cv2.cvtColor(Hf512.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
                ab_Hf512 = lab_hf512[:, :, 1:3].transpose(2, 0, 1).astype(np.float32)
                xf = torch.from_numpy(T.norm_input5(L512[:, ::-1][None], ab_flip[:, :, ::-1][None],
                                                    conf.numpy()[:, ::-1][None],
                                                    ab_Hf512[:, :, ::-1][None]).astype(np.float32)).cuda()
                ab_Rf = ab_Hf512[:, :, ::-1] + model(xf)[0].cpu().numpy()[:, :, ::-1]
            else:
                x = torch.from_numpy(T.norm_input(L512[None], ab_raw[None], conf.numpy()[None])).cuda()
                dR = model(x)[0].cpu().numpy()
                ab_R = ab_raw + dR
                xf = torch.from_numpy(T.norm_input(L512[:, ::-1][None], ab_flip[:, :, ::-1][None], conf.numpy()[:, ::-1][None])).cuda()
                ab_Rf = ab_flip[:, :, ::-1] + model(xf)[0].cpu().numpy()[:, :, ::-1]
        raw_img = to_img(orig, ab_raw)
        R_img = to_img(orig, ab_R)
        Rf_img = to_img(orig, ab_Rf)
        # raw 的翻转对照：用 ab_flip 翻回后重建
        rawf_img = to_img(orig, ab_flip[:, :, ::-1].copy())
        wr(outdir / "raw" / f"{stem}.jpg", raw_img)
        wr(outdir / "R" / f"{stem}.jpg", R_img)
        masks, n = parser.masks(orig, torch)
        skin = masks.get("skin", np.zeros(orig.shape[:2], np.float32))
        lab_h = cv2.cvtColor(H.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
        rep[stem] = {
            "size": f"{orig.shape[1]}x{orig.shape[0]}", "faces": n,
            "raw": metrics(raw_img, skin, rawf_img),
            "H": metrics(H, skin, Hf),
            "R": metrics(R_img, skin, Rf_img),
        }
        print("done", stem, flush=True)

    keys = ["C_all", "C_high", "C_shadow", "colorfulness", "flip_dab_all", "skin_C",
            "skin_hue_disp", "skin_hue_err"]
    print(f"{'metric':14s}{'raw':>9}{'H':>9}{'R':>9}   p(R vs H)")
    summ = {}
    for k in keys:
        vals = {m: np.array([rep[s][m].get(k, np.nan) for s in stems], float) for m in ("raw", "H", "R")}
        ok = ~np.isnan(vals["raw"])
        p = wilcoxon(vals["R"][ok], vals["H"][ok]).pvalue if ok.sum() >= 6 else float("nan")
        print(f"{k:14s}{np.nanmean(vals['raw']):9.2f}{np.nanmean(vals['H']):9.2f}{np.nanmean(vals['R']):9.2f}   {p:.2e}")
        summ[k] = {m: float(np.nanmean(vals[m])) for m in ("raw", "H", "R")} | {"p_R_vs_H": float(p)}
    (HERE / "eval_hist.json").write_text(json.dumps(
        {"summary": summ, "per_image": rep}, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- 视觉对照图 4 栏 ----
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 22)
    W, Hc = 400, 330
    def cell(p):
        im = Image.open(p).convert("RGB")
        im.thumbnail((W - 12, Hc - 12))
        bg = Image.new("RGB", (W, Hc), "white")
        bg.paste(im, ((W - im.width) // 2, (Hc - im.height) // 2))
        return bg
    for si in range(0, len(stems), 5):
        group = stems[si:si + 5]
        canvas = Image.new("RGB", (W * 4, (Hc + 40) * len(group) + 46), "white")
        dr = ImageDraw.Draw(canvas)
        for ci, t in enumerate(["原图", "DDColor raw", "启发式 best（手调六项）", "Learned refiner（本实验）"]):
            dr.text((ci * W + 12, 10), t, fill=(20, 40, 80), font=font)
        for ri, stem in enumerate(group):
            y = 46 + ri * (Hc + 40)
            dr.text((6, y), stem, fill=(60, 60, 60), font=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 15))
            for ci, p in enumerate([AB3 / "orig" / f"{stem}.jpg", outdir / "raw" / f"{stem}.jpg",
                                    AB3 / "direct" / f"{stem}__orig_color.jpg", outdir / "R" / f"{stem}.jpg"]):
                canvas.paste(cell(p), (ci * W, y + 22))
        canvas.save(outdir / f"sheet_{si//5+1}.jpg", quality=90)
        print("sheet", si // 5 + 1)


if __name__ == "__main__":
    main()
