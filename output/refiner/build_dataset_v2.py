#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""给 data/*/*.npz 增量补 ab_H 字段（手调 best 管线 512 输出图的 ab 通道）。
依赖 test_gray/{stem}_color.jpg（run_h_all.py 产物）。"""
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
GRAY = HERE / "test_gray"


def ab_from_color(path):
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    assert img is not None, path
    assert img.shape[:2] == (512, 512), (path, img.shape)
    lab = cv2.cvtColor((img / 255.0).astype(np.float32), cv2.COLOR_BGR2Lab)
    return lab[:, :, 1:3].astype(np.float16).transpose(2, 0, 1)  # (2,512,512)


def main(limit=0):
    npzs = sorted((HERE / "data").glob("*/*.npz"))
    if limit:
        npzs = npzs[:limit]
    missing_h = [f for f in npzs if not (GRAY / f"{f.stem}_color.jpg").exists()]
    if missing_h:
        print("缺 H 输出", len(missing_h), "张，示例:", missing_h[0].stem, flush=True)
        sys.exit(1)
    n_done = 0
    for i, f in enumerate(npzs):
        d = dict(np.load(f))
        if "ab_H" in d:
            continue
        d["ab_H"] = ab_from_color(GRAY / f"{f.stem}_color.jpg")
        np.savez(f, **d)
        n_done += 1
        if (i + 1) % 100 == 0:
            print(f"[{i + 1}/{len(npzs)}] 补写 {n_done}", flush=True)
    print("done, updated", n_done, "/", len(npzs), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
