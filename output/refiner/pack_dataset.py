#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 data/{split}/*.npz 打包成单文件 memmap 友好的 .npy（float16）。
布局 (N, 8, 512, 512)：[L, ab_raw_a, ab_raw_b, conf, ab_H_a, ab_H_b, ab_gt_a, ab_gt_b]
用途：v6 数据量 ×3 后全量加载内存吃紧（~12GB），memmap 由 OS page cache 管理。
只处理带 ab_H 的 npz；train.py --packed 读取。"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
PACKED = HERE / "packed"

CH = ["L", "ab_raw_a", "ab_raw_b", "conf", "ab_H_a", "ab_H_b", "ab_gt_a", "ab_gt_b"]


def pack_split(split):
    files = sorted((DATA / split).glob("*.npz"))
    keep = []
    arrs = []
    for f in files:
        d = np.load(f)
        if "ab_H" not in d:
            continue
        stack = np.concatenate([
            d["L"][None].astype(np.float16),
            d["ab_raw"].astype(np.float16),
            d["conf"][None].astype(np.float16),
            d["ab_H"].astype(np.float16),
            d["ab_gt"].astype(np.float16).transpose(2, 0, 1),
        ], 0)  # (8,512,512)
        arrs.append(stack)
        keep.append(f.stem)
    out = PACKED / f"{split}.npy"
    big = np.empty((len(arrs), 8, 512, 512), dtype=np.float16)
    for i, a in enumerate(arrs):
        big[i] = a
    np.save(out, big)
    (PACKED / f"{split}_ids.json").write_text(json.dumps(keep), encoding="utf-8")
    print(f"{split}: {len(arrs)} imgs -> {out} ({out.stat().st_size/1e9:.2f} GB)", flush=True)


def main():
    PACKED.mkdir(exist_ok=True)
    for s in ("train", "val", "test"):
        pack_split(s)


if __name__ == "__main__":
    main()
