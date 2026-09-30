#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
《走进一张照片》 W2 管线 · 老照片修复 + 上色

流程（--stage all 按此顺序，各阶段以子进程隔离——GFPGAN 用的 pip 版 basicsr
与 DDColor 自带的 vendored basicsr 不能共存于同一进程）：
    faces : GFPGAN v1.4 人脸修复/增强（黑白照可直接处理；无人脸自动跳过）
    color : DDColor 上色（只对灰度图生效；彩色图原样通过）

用法：
    python pipeline/restore_photo.py <照片...> --stage all
    python pipeline/restore_photo.py assets/photos/commons/pd_Mao_Zedong_1936_jpg.jpg
    python pipeline/restore_photo.py <照片> --stage color --input-size 512

输出：<原名>_restored.jpg（修复后）、<原名>_color.jpg（上色后，全链路最终产物）
模型：models/gfpgan/GFPGANv1.4.pth 与 models/ddcolor/ddcolor_modelscope.bin
     （缺失时 color/faces 阶段会给出下载提示）
"""
import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
DDCOLOR_DIR = PROJECT / "third_party" / "DDColor"
GFPGAN_MODEL = PROJECT / "models" / "gfpgan" / "GFPGANv1.4.pth"
DDCOLOR_MODEL = PROJECT / "models" / "ddcolor" / "ddcolor_modelscope.bin"


def is_grayscale(img: np.ndarray) -> bool:
    """三通道方差极小视为灰度图（老照片判断）"""
    if img.ndim < 3 or img.shape[2] < 3:
        return True
    diff = img[:, :, 2].astype(int) - img[:, :, 0].astype(int)
    return float(np.abs(diff).mean()) < 4.0


# ------------------------------------------------------------------ faces 阶段 #

def stage_faces(paths: list[Path], upscale: int = 1) -> None:
    from gfpgan import GFPGANer

    if not GFPGAN_MODEL.exists():
        sys.exit(f"缺少 GFPGAN 权重 {GFPGAN_MODEL}\n"
                 "下载：https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth")
    restorer = GFPGANer(model_path=str(GFPGAN_MODEL), upscale=upscale,
                        arch="clean", channel_multiplier=2, bg_upsampler=None)
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            print(f"[跳过] 读不到 {p}")
            continue
        try:
            _, _, restored = restorer.enhance(img, has_aligned=False,
                                              only_center_face=False, paste_back=True)
        except Exception as e:
            print(f"[失败] {p.name}: {e}")
            continue
        out = p.with_name(p.stem + "_restored.jpg")
        if restored is None:
            print(f"[无人脸] {p.name}，原样进入下一段")
            restored = img
        cv2.imwrite(str(out), restored, [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(f"[完成] {p.name} -> {out.name}")


# ------------------------------------------------------------------ color 阶段 #

def stage_color(paths: list[Path], input_size: int = 512) -> None:
    if not DDCOLOR_MODEL.exists():
        sys.exit(f"缺少 DDColor 权重 {DDCOLOR_MODEL}\n"
                 "下载：https://hf-mirror.com/piddnad/ddcolor_modelscope/resolve/main/pytorch_model.bin")
    # DDColor 的 vendored basicsr 必须先于 pip basicsr 入栈 —— 本阶段独占进程
    sys.path.insert(0, str(DDCOLOR_DIR))
    import torch
    from ddcolor import DDColor, ColorizationPipeline, build_ddcolor_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[上色] 设备: {device}")
    model = build_ddcolor_model(
        DDColor, model_path=str(DDCOLOR_MODEL), input_size=input_size,
        model_size="large", device=device,
    )
    pipe = ColorizationPipeline(model, input_size=input_size, device=device)

    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            print(f"[跳过] 读不到 {p}")
            continue
        if not is_grayscale(img):
            print(f"[彩色] {p.name} 已是彩色，跳过上色")
            continue
        out_img = pipe.process(img)
        out = p.with_name(p.stem + "_color.jpg")
        cv2.imwrite(str(out), out_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(f"[完成] {p.name} -> {out.name}")


# ---------------------------------------------------------------------- 驱动 #

def self_run(stage: str, paths: list[Path], input_size: int) -> None:
    """以子进程重新执行本脚本的单个阶段（隔离 basicsr 冲突）"""
    cmd = [sys.executable, str(Path(__file__).resolve()), "--stage", stage,
           "--input-size", str(input_size)] + [str(p) for p in paths]
    r = subprocess.run(cmd)
    if r.returncode != 0:
        sys.exit(f"阶段 {stage} 失败")


def main() -> None:
    ap = argparse.ArgumentParser(description="老照片修复+上色管线")
    ap.add_argument("images", nargs="+", help="输入照片（可多张）")
    ap.add_argument("--stage", default="all", choices=["all", "faces", "color"])
    ap.add_argument("--input-size", type=int, default=512, help="DDColor 输入边长")
    args = ap.parse_args()

    paths = []
    for a in args.images:
        p = Path(a)
        if p.exists():
            paths.append(p)
        else:
            print(f"[跳过] 不存在: {a}")
    if not paths:
        sys.exit("没有可处理的图片")

    if args.stage == "faces":
        stage_faces(paths)
    elif args.stage == "color":
        stage_color(paths, args.input_size)
    else:  # all: 阶段隔离
        self_run("faces", paths, args.input_size)
        # 修复产物进入上色段
        color_inputs = []
        for p in paths:
            r = p.with_name(p.stem + "_restored.jpg")
            color_inputs.append(r if r.exists() else p)
        self_run("color", color_inputs, args.input_size)


if __name__ == "__main__":
    main()
