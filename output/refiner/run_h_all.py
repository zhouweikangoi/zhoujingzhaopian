#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""对全部 1060 张 npz 跑手调启发式 best（--preset best --input-size 512）。
自生成灰度 png（eval_gt 的 make_gray_inputs 只认 test 子目录）。
已存在的 _color.jpg 跳过（不 --force 重跑）。分批 subprocess 规避命令行长度限制。"""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GRAY = HERE / "test_gray"
DATA = HERE / "data"


def make_pngs(npzs):
    GRAY.mkdir(exist_ok=True)
    made = 0
    for f in npzs:
        out = GRAY / f"{f.stem}.png"
        if out.exists():
            continue
        d = np.load(f)
        l = d["L"].astype(np.float32) / 2.55
        lab = np.stack([l, np.zeros_like(l), np.zeros_like(l)], -1)
        rgb = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)
        bgr = (np.clip(rgb, 0, 1) * 255).round().astype(np.uint8)
        cv2.imencode(".png", bgr)[1].tofile(str(out))
        made += 1
    print("pngs made", made, flush=True)


def main():
    npzs = sorted(DATA.glob("*/*.npz"))
    print("npz total", len(npzs), flush=True)
    make_pngs(npzs)
    todo = [f for f in npzs if not (GRAY / f"{f.stem}_color.jpg").exists()]
    print("todo", len(todo), flush=True)
    BATCH = 250
    for bi in range(0, len(todo), BATCH):
        batch = todo[bi:bi + BATCH]
        pngs = [str(GRAY / f"{f.stem}.png") for f in batch]
        cmd = [sys.executable, str(ROOT / "pipeline" / "restore_photo.py"), *pngs,
               "--stage", "color", "--preset", "best", "--force", "--input-size", "512"]
        with open(HERE / "h_all.log", "a", encoding="utf-8") as fh:
            r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=str(ROOT))
        done = sum((GRAY / f"{f.stem}_color.jpg").exists() for f in npzs)
        print(f"batch {bi // BATCH + 1} exit {r.returncode} done {done}/{len(npzs)}", flush=True)
    print("all done", flush=True)


if __name__ == "__main__":
    main()
