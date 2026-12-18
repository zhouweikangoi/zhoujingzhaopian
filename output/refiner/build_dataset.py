#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
E053 数据集构建：彩图 → (退化灰度 L, DDColor raw ab, flip 置信度, GT ab)

每条样本 512×512：
  L      uint8   退化后的灰度亮度（0..255，即 Lab L×2.55）
  ab_raw float16 DDColor(modelscope, 512) 对退化灰度图的 ab 预测（Lab 单位）
  conf   float16 |ab_raw(原图) − ab_raw(水平翻转)| 的通道均值 = 不确定性代理
  ab_gt  float16 原彩图的 ab（真值）

保存 output/refiner/data/{train,val,test}/*.npz，split 按图片 id 哈希 80/10/10。
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
DATA = HERE / "data"
sys.path.insert(0, str(ROOT / "third_party" / "DDColor"))
from ddcolor import DDColor, build_ddcolor_model  # noqa: E402

SIZE = 512
MODEL = ROOT / "models" / "ddcolor" / "ddcolor_modelscope.bin"


def split_of(pid: str) -> str:
    h = int(hashlib.md5(pid.encode()).hexdigest(), 16) % 100
    return "train" if h < 80 else ("val" if h < 90 else "test")


def read_bgr(p: Path):
    img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    img = img[y0:y0 + s, x0:x0 + s]
    return cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def gray_to_model_rgb(l8: np.ndarray) -> torch.Tensor:
    """L(0..255 uint8) → Lab(L,0,0) → RGB float 0..1 → tensor(1,3,512,512)"""
    l = l8.astype(np.float32) / 255.0 * 100.0
    lab = np.stack([l, np.zeros_like(l), np.zeros_like(l)], -1)
    rgb = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)
    return torch.from_numpy(rgb.transpose(2, 0, 1)).float().unsqueeze(0)


def degrade_l(l8: np.ndarray, rng: np.random.Generator):
    """在 L 通道上模拟老照片退化，返回 (L_deg uint8, mode 描述)"""
    f = l8.astype(np.float32) / 255.0
    modes = []
    # 1) 褪色 / 低对比（常驻候选，概率高）
    if rng.random() < 0.65:
        c = rng.uniform(0.55, 0.95)
        shift = rng.uniform(-0.02, 0.06)
        f = (f - 0.5) * c + 0.5 + shift
        modes.append(f"fade{c:.2f}")
    # 2) gamma
    if rng.random() < 0.25:
        g = rng.uniform(0.8, 1.25)
        f = np.clip(f, 0, 1) ** g
        modes.append(f"gam{g:.2f}")
    f = np.clip(f, 0, 1)
    l = (f * 255).astype(np.uint8)
    # 3) 模糊
    if rng.random() < 0.35:
        sig = rng.uniform(0.3, 1.4)
        l = cv2.GaussianBlur(l, (0, 0), sig)
        modes.append(f"blur{sig:.1f}")
    # 4) 低清
    if rng.random() < 0.25:
        s = rng.uniform(0.5, 0.8)
        h, w = l.shape
        small = cv2.resize(l, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA)
        l = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        modes.append(f"low{s:.2f}")
    # 5) 噪声
    if rng.random() < 0.35:
        ns = rng.uniform(1.5, 6.0)
        l = np.clip(l.astype(np.float32) + rng.normal(0, ns, l.shape), 0, 255).astype(np.uint8)
        modes.append(f"noise{ns:.1f}")
    # 6) JPEG
    if rng.random() < 0.35:
        q = int(rng.uniform(35, 85))
        ok, buf = cv2.imencode(".jpg", l, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        l = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        modes.append(f"jpg{q}")
    return l, "+".join(modes) if modes else "clean"


def main():
    mf = HERE / "manifest.json"
    if mf.exists():
        manifest = json.loads(mf.read_text(encoding="utf-8"))
    else:
        manifest = [{"id": f.stem, "file": f.name} for f in sorted(RAW.glob("*.jpg"))]
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    if limit:
        manifest = manifest[:limit]
    print("manifest items", len(manifest), flush=True)
    for s in ("train", "val", "test"):
        (DATA / s).mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    model = build_ddcolor_model(DDColor, model_path=str(MODEL), input_size=SIZE,
                                model_size="large", device=device)
    model.eval()
    rng = np.random.default_rng(20261218)

    done = 0
    t0 = time.time()
    meta = []
    for it in manifest:
        pid = it["id"]
        sp = split_of(pid)
        out = DATA / sp / f"{pid}.npz"
        if out.exists():
            done += 1
            continue
        img = read_bgr(RAW / it["file"])
        if img is None:
            continue
        lab = cv2.cvtColor((img / 255.0).astype(np.float32), cv2.COLOR_BGR2Lab)
        L_clean = lab[:, :, 0]                      # 0..100
        ab_gt = lab[:, :, 1:3]                       # GT ab (float32)
        l8 = np.clip(L_clean * 2.55, 0, 255).round().astype(np.uint8)
        l8_deg, mode = degrade_l(l8, rng)

        with torch.inference_mode():
            x = gray_to_model_rgb(l8_deg).to(device)
            ab1 = model(x)[0].float().cpu()           # (2,512,512)
            ab2 = model(torch.flip(x, [3]))[0].float().cpu()
            ab2 = torch.flip(ab2, [2])
        conf = (ab1 - ab2).abs().mean(0)             # (512,512)
        ab_raw = ab1.numpy()
        # 合理性检查
        if not np.isfinite(ab_raw).all():
            print("skip nonfinite", pid)
            continue
        np.savez_compressed(
            out,
            L=l8_deg,
            ab_raw=ab_raw.astype(np.float16),
            conf=conf.numpy().astype(np.float16),
            ab_gt=ab_gt.astype(np.float16),
            pid=pid, mode=mode,
        )
        meta.append({"id": pid, "split": sp, "mode": mode,
                     "ab_raw_absmean": float(np.abs(ab_raw).mean()),
                     "gt_absmean": float(np.abs(ab_gt).mean())})
        done += 1
        if done % 50 == 0:
            print(f"[{done}/{len(manifest)}] {time.time()-t0:.0f}s last={mode}", flush=True)
    (HERE / "data_meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print("done", done, f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
