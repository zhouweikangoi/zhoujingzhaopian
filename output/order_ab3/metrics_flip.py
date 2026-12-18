# -*- coding: utf-8 -*-
"""E052 翻转一致性指标：同一条件水平翻转后重跑，翻回与原结果比 Δab。"""
import json
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).parent
rep = json.loads((OUT / "report.json").read_text(encoding="utf-8"))
meta = json.loads((OUT / "conditions.json").read_text(encoding="utf-8"))
ROOT = Path(__file__).resolve().parents[2]


def rd(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def ab(img):
    lab = cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    return lab[:, :, 1], lab[:, :, 2]


# ROI 重新从 orig 读（与 metrics.py 同口径用解析掩码，这里简化：用掩码文件不存，
# 直接对每个 cond 用 A 图重新解析会让退化样本丢 ROI，因此 ROI 用 orig 解析一次。
import sys
import torch
sys.path.insert(0, str(ROOT / "pipeline"))
from restore_photo import _FaceParser  # noqa: E402

parser = _FaceParser(ROOT / "gfpgan" / "weights", torch.device("cuda"))
roi = {}
for p in meta["photos"]:
    raw = rd(OUT / "orig" / f"{p['name']}.jpg")
    masks, _ = parser.masks(raw, torch)
    roi[p["name"]] = masks.get("skin", np.zeros(raw.shape[:2], np.float32)) > 0.5

for c in meta["conditions"]:
    cond, photo = c["cond"], c["photo"]
    A = rd(OUT / "direct" / f"{cond}_color.jpg")
    Af = cv2.flip(rd(OUT / "direct_flip" / f"{cond}_color.jpg"), 1)
    B = rd(OUT / "restore_first" / f"{cond}_restored_color.jpg")
    Bf = cv2.flip(rd(OUT / "restore_flip" / f"{cond}_restored_color.jpg"), 1)
    m = roi[photo]
    for key, img, imgf in (("A", A, Af), ("B", B, Bf)):
        a1, b1 = ab(img)
        a2, b2 = ab(imgf)
        d = np.sqrt((a1 - a2) ** 2 + (b1 - b2) ** 2)
        rep[cond][key]["flip_dab_all"] = round(float(d.mean()), 3)
        if m.sum() >= 50:
            rep[cond][key]["flip_dab_skin"] = round(float(d[m].mean()), 3)

(OUT / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
print("flip metrics merged")
