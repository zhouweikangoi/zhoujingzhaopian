#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E053 现代 test 集视觉检查：GT 彩图 | 退化灰度 | raw | H | R"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "pipeline"))
import train as T  # noqa: E402
from restore_photo import _FaceParser  # noqa: E402

GRAY = HERE / "test_gray"
OUT = HERE / "gt_sheets"
OUT.mkdir(exist_ok=True)


def rd(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def main():
    ck = torch.load(HERE / "refiner_best.pt", map_location="cuda", weights_only=False)
    kind = ck.get("kind", "residual")
    if kind == "residual_H":
        model = T.Refiner(base=ck.get("base_ch", ck.get("base", 32)), out_scale=ck.get("out_scale", 15.0), in_ch=6).cuda()
    else:
        model = T.Refiner(base=ck["base"], out_scale=ck["out_scale"], kind=kind).cuda()
    model.load_state_dict(ck["state_dict"])
    model.eval()
    files = sorted((HERE / "data" / "test").glob("*.npz"))[:12]
    W, Hc = 330, 330
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 20)
    cols = ["GT 原彩图", "退化灰度输入", "DDColor raw", "启发式 best", "Learned refiner"]
    canvas = Image.new("RGB", (W * len(cols) + 8, (Hc + 34) * len(files) + 40), "white")
    dr = ImageDraw.Draw(canvas)
    for ci, c in enumerate(cols):
        dr.text((ci * W + 10, 8), c, fill=(20, 40, 80), font=font)
    with torch.inference_mode():
        for ri, f in enumerate(files):
            d = np.load(f)
            ab_H = d["ab_H"].astype("f4") if kind == "residual_H" else d["ab_raw"].astype("f4")
            if kind == "residual_H":
                x = torch.from_numpy(T.norm_input5(d["L"][None], d["ab_raw"].astype("f4")[None],
                                                   d["conf"].astype("f4")[None], ab_H[None]).astype(np.float32)).cuda()
            else:
                x = torch.from_numpy(T.norm_input(d["L"][None], d["ab_raw"].astype("f4")[None], d["conf"].astype("f4")[None])).cuda()
            ab_r = ab_H + model(x)[0].cpu().numpy()
            pid = f.stem
            L = d["L"].astype("f4") / 2.55
            a, b = ab_r
            lab = np.stack([L, a, b], -1)
            Rimg = (np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2BGR), 0, 1) * 255).round().astype(np.uint8)
            paths = [HERE / "gt_dbg" / f"{pid}_gt.jpg", HERE / "gt_dbg" / f"{pid}_gray.png",
                     HERE / "gt_dbg" / f"{pid}_raw.jpg", GRAY / f"{pid}_color.jpg"]
            # 生成 GT/raw/gray 缓存（若不存在）
            if not paths[0].exists():
                (HERE / "gt_dbg").mkdir(exist_ok=True)
                # 从原始下载图取回同 id（512 中心裁剪）
                src = HERE / "raw" / f"{pid}.jpg"
                img = rd(src)
                h, w = img.shape[:2]; s = min(h, w)
                img = cv2.resize(img[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s], (512, 512))
                cv2.imencode(".jpg", img)[1].tofile(str(paths[0]))
                g8 = (d["L"]).astype(np.uint8)
                cv2.imencode(".png", cv2.cvtColor(g8, cv2.COLOR_GRAY2BGR))[1].tofile(str(paths[1]))
                Lab = np.stack([L, d["ab_raw"].astype("f4")[0], d["ab_raw"].astype("f4")[1]], -1)
                raw = (np.clip(cv2.cvtColor(Lab, cv2.COLOR_Lab2BGR), 0, 1) * 255).round().astype(np.uint8)
                cv2.imencode(".jpg", raw)[1].tofile(str(paths[2]))
            cells = []
            for p in paths:
                im = Image.open(p).convert("RGB")
                im.thumbnail((W - 10, Hc - 10))
                bg = Image.new("RGB", (W, Hc), "white")
                bg.paste(im, ((W - im.width) // 2, (Hc - im.height) // 2))
                cells.append(bg)
            imR = Image.fromarray(cv2.cvtColor(Rimg, cv2.COLOR_BGR2RGB))
            imR.thumbnail((W - 10, Hc - 10))
            bg = Image.new("RGB", (W, Hc), "white")
            bg.paste(imR, ((W - imR.width) // 2, (Hc - imR.height) // 2))
            cells.append(bg)
            y = 40 + ri * (Hc + 34)
            for ci, c in enumerate(cells):
                canvas.paste(c, (ci * W, y))
    canvas.save(OUT / "test_sheet_1.jpg", quality=88)
    print("saved", OUT / "test_sheet_1.jpg", canvas.size)


if __name__ == "__main__":
    main()
