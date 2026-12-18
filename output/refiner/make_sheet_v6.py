#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E053b v6 视觉对照：GT | 退化灰度 | raw | H | v5 | v6 六栏。
挑图：按 GT 平均彩度（C_gt>15 像素占比）降序取 10 张（彩色内容多的最能看出 cr 差异）。"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import train as T  # noqa: E402

GRAY = HERE / "test_gray"
OUT = HERE / "gt_sheets"
OUT.mkdir(exist_ok=True)
DATA = HERE / "data" / "test"


def load_model(name, ck):
    c = torch.load(HERE / ck, map_location="cuda", weights_only=False)
    m = T.Refiner(base=c.get("base_ch", 32), out_scale=c.get("out_scale", 15.0), in_ch=6).cuda()
    m.load_state_dict(c["state_dict"])
    m.eval()
    print(f"loaded {name} base={c.get('base_ch')} epoch={c.get('epoch')}")
    return m


def render(L, ab):
    lab = np.stack([L, ab[0], ab[1]], -1)
    return (np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2BGR), 0, 1) * 255).round().astype(np.uint8)


def main():
    v5 = load_model("v5", "refiner_best.pt")
    v6 = load_model("v6", "refiner_v6.pt")

    files = sorted(DATA.glob("*.npz"))
    scored = []
    for f in files:
        d = np.load(f)
        Cg = np.sqrt(d["ab_gt"].astype(np.float32)[:, :, 0] ** 2 + d["ab_gt"].astype(np.float32)[:, :, 1] ** 2)
        scored.append((float((Cg > 15).mean()), f))
    scored.sort(reverse=True)
    picks = [f for _, f in scored[:10]]
    print("picked:", [f.stem for f in picks])

    W, Hc = 300, 300
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 18)
    cols = ["GT 真彩", "退化灰度", "DDColor raw", "启发式 H", "v5 (0.93M)", "v6 (3.73M)"]
    canvas = Image.new("RGB", (W * len(cols) + 8, (Hc + 32) * len(picks) + 36), "white")
    dr = ImageDraw.Draw(canvas)
    for ci, c in enumerate(cols):
        dr.text((ci * W + 10, 6), c, fill=(20, 40, 80), font=font)
    with torch.inference_mode():
        for ri, f in enumerate(picks):
            d = np.load(f)
            L8 = d["L"].astype(np.float32)
            L = L8 / 2.55
            ab_H = d["ab_H"].astype(np.float32)
            x = torch.from_numpy(T.norm_input5(L8[None], d["ab_raw"].astype(np.float32)[None],
                                               d["conf"].astype(np.float32)[None], ab_H[None]).astype(np.float32)).cuda()
            ab5 = ab_H + v5(x)[0].cpu().numpy()
            ab6 = ab_H + v6(x)[0].cpu().numpy()
            imgs = [
                (HERE / "raw" / f"{f.stem}.jpg", "gt"),
                (None, render(L8, np.zeros((2, 512, 512), np.float32))),
                (None, render(L, d["ab_raw"].astype(np.float32))),
                (GRAY / f"{f.stem}_color.jpg", None),
                (None, render(L, ab5)),
                (None, render(L, ab6)),
            ]
            y = 36 + ri * (Hc + 32)
            for ci, (path, arr) in enumerate(imgs):
                if path is not None:
                    im = Image.open(str(path)).convert("RGB")
                    # GT 行：raw 中心裁剪与数据集口径一致
                    if path.name.endswith(f"{f.stem}.jpg") and ci == 0:
                        a = np.asarray(im)
                        h, w = a.shape[:2]; s = min(h, w)
                        a = cv2.resize(a[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s], (512, 512))
                        im = Image.fromarray(a)
                else:
                    im = Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))
                im.thumbnail((W - 8, Hc - 8))
                bg = Image.new("RGB", (W, Hc), "white")
                bg.paste(im, ((W - im.width) // 2, (Hc - im.height) // 2))
                canvas.paste(bg, (ci * W, y))
    canvas.save(OUT / "v6_sheet.jpg", quality=88)
    print("saved", OUT / "v6_sheet.jpg", canvas.size)


if __name__ == "__main__":
    main()
