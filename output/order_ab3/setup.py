# -*- coding: utf-8 -*-
"""E052 顺序对照（扩样 + 退化分层）：10 张带脸照片 × 7 退化档 = 70 个条件。

目的：E051 只有 8 张图、单一原图档，各指标无一显著。本实验把样本扩到
70 个条件（按 10 张原图聚类），并加上 6 种退化，模拟不同质量的老照片，
检验「先修复再上色」的作用是否随输入质量（清晰度/压缩/分辨率/褪色/噪声）
变化，以及总体效应是否稳定。

输出：direct/<cond>.jpg 与 restore_first/<cond>.jpg（两组输入逐字节相同）
"""
from pathlib import Path
import json

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent

PHOTOS = [
    ("assets/photos/coursework/woman_pongee_1920s.jpg", "p01_woman_1920s"),
    ("assets/photos/commons/pd_Mao_1925_jpg.jpg", "p02_1925"),
    ("assets/photos/commons/pd_Mao_Zedong_1920_01_jpg.jpg", "p03_1920_01"),
    ("assets/photos/commons/pd_Mao_Zedong_1920_02_jpg.jpg", "p04_1920_02"),
    ("assets/photos/commons/pd_Mao_Zedong_1936_jpg.jpg", "p05_1936"),
    ("assets/photos/commons/pd_Chiang_Kai_shek_and_Mao_Zedong_cropped_jpg.jpg", "p06_cropped_pair"),
    ("assets/photos/commons/pd_Mao_Zedong_before_going_to_Chongqing_jpg.jpg", "p07_chongqing_group"),
    ("assets/photos/commons/pd_Li_Min_jpg.jpg", "p08_li_min"),
    ("assets/photos/commons/pd_1936_Mao_and_third_wife_He_Zizhen_jpg.jpg", "p09_he_zizhen"),
    ("assets/photos/commons/pd_Mao_Zedong_leaving_Yan_an_to_Chongqing_jpg.jpg", "p10_leaving_yanan"),
]

DEGRADES = [
    ("orig", "原图（无退化）"),
    ("blur12", "轻模糊 σ=1.2"),
    ("blur22", "中模糊 σ=2.2"),
    ("jpeg22", "JPEG 质量 22 重压缩"),
    ("lowres50", "低清：短边 50% 下采样再放大"),
    ("fade", "褪色：对比度 ×0.70 + 黑位 +26"),
    ("noise12", "颗粒/噪声：高斯 σ=12"),
]


def rd(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def wr(p, img, q=95):
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    assert ok, p
    buf.tofile(str(p))


def degrade(img, kind):
    if kind == "orig":
        return img
    if kind == "blur12":
        return cv2.GaussianBlur(img, (0, 0), 1.2)
    if kind == "blur22":
        return cv2.GaussianBlur(img, (0, 0), 2.2)
    if kind == "jpeg22":
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 22])
        assert ok
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if kind == "lowres50":
        h, w = img.shape[:2]
        small = cv2.resize(img, (max(1, int(round(w * 0.5))), max(1, int(round(h * 0.5)))),
                           interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    if kind == "fade":
        return np.clip(img.astype(np.float32) * 0.70 + 26.0, 0, 255).astype(np.uint8)
    if kind == "noise12":
        rng = np.random.default_rng(20261218)
        n = rng.normal(0.0, 12.0, img.shape).astype(np.float32)
        return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)
    raise ValueError(kind)


for sub in ("direct", "restore_first", "orig"):
    (OUT / sub).mkdir(parents=True, exist_ok=True)

conds = []
for rel, name in PHOTOS:
    img = rd(ROOT / rel)
    assert img is not None, rel
    wr(OUT / "orig" / f"{name}.jpg", img)
    for kind, desc in DEGRADES:
        cond = f"{name}__{kind}"
        deg = degrade(img, kind)
        for branch in ("direct", "restore_first"):
            wr(OUT / branch / f"{cond}.jpg", deg)
        conds.append({"cond": cond, "photo": name, "degrade": kind,
                      "source": rel, "size": f"{img.shape[1]}x{img.shape[0]}"})

meta = {"photos": [{"name": n, "source": r} for r, n in PHOTOS],
        "degrades": [{"kind": k, "desc": d} for k, d in DEGRADES],
        "conditions": conds}
(OUT / "conditions.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
print("ready conditions:", len(conds))
