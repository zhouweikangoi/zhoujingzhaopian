#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
《走进一张照片》 L1 管线 · 视差渲染驱动

流程：输入照片 -> Depth-Anything 估计深度 -> GPU 视差着色 -> 相机运动 -> 视频
相机运动（-m）为本项目自主设计的镜头语言，部分参考 depthflow 官方 examples/presets.py。

用法示例：
    python pipeline/render_parallax.py assets/photos/test_old_photo.jpg -m fly-in -t 6 -r 1280x720
    python pipeline/render_parallax.py assets/photos/p02.jpg -m sway -t 4 -r 1920x1080

注意：首次运行会从 HuggingFace 下载深度模型（国内网络请设置
    set HF_ENDPOINT=https://hf-mirror.com  或 Git Bash: export HF_ENDPOINT=https://hf-mirror.com）
"""
import argparse
import math
from pathlib import Path

from PIL import Image

from depthflow.scene import DepthScene


def smoothstep(t: float) -> float:
    """平滑缓动 0->1，比线性更有'呼吸感'"""
    t = min(max(t, 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


# ---------------------------------------------------------------- 相机运动预设 #

class FlyIn(DepthScene):
    """镜头飞入 v2（对齐参考片的推进感，2026-09 重写）：
    缓入 -> 高速冲刺 -> 缓出停稳；大幅 zoom 深入 + 前段快速建立视差
    + 边缘景深模糊（掩盖强视差下的边缘拉伸，并营造空气感）。
    推荐参数：-t 8 --fps 60 --motion-blur 3（帧混合产生速度线，
    静止段相邻帧几乎相同、模糊自动消失，等效"速度正比运动模糊"）。
    """

    def update(self):
        t = min(max(self.tau, 0.0), 1.0)
        # smootherstep：速度中间快、两头慢，接近飞行器的加减速体感
        e = t * t * t * (t * (6.0 * t - 15.0) + 10.0)
        # 推进：zoom 大幅下降 = 镜头深入照片（0.62 约剩四成画面，
        # 再深会触发分层深度的边缘撕裂，收益为负）
        self.state.zoom = 1.00 - 0.38 * e
        # 视差高度：前 45% 快速建立到 0.75，结尾收 25%，为"合拢"留出落幅
        build = min(t / 0.45, 1.0)
        release = 1.0 - 0.25 * smoothstep(max((t - 0.72) / 0.28, 0.0))
        self.state.height = 0.15 + 0.60 * build * release
        # 透视感渐显（近大远小的"走深"错觉来源）
        self.state.isometric = 0.10 + 0.40 * e
        # 路径：横向 S 形漂移 + 纵向缓慢移动（相机路径不是直线才有"飞"感）
        self.state.offset = (
            0.16 * math.sin(t * math.pi * 0.9),
            -0.10 * e,
        )
        self.state.steady = 0.30
        self.state.focus = 0.25
        # 边缘伪影控制：不用镜片模糊（强形变下出彩色镶边），
        # 改用暗角压暗边缘，撕裂感弱化为"阴影"
        self.state.vignette.intensity = 0.20
        self.state.vignette.decay = 18.0


class Sway(DepthScene):
    """轻摆：小幅环移循环，适合人像（照片的'呼吸感'）"""

    def update(self):
        self.state.height = 0.28
        self.state.isometric = 0.55
        self.state.steady = 0.30
        self.state.offset = (
            0.45 * math.sin(self.cycle),
            0.08 * math.sin(2.0 * self.cycle),
        )


class Circle(DepthScene):
    """环绕：圆形视差（参考官方 presets 改写参数）"""

    def update(self):
        intensity = 0.50
        self.state.isometric = 0.60
        self.state.steady = 0.30
        self.state.offset = (
            intensity * math.sin(self.cycle + math.pi / 2.0),
            intensity * math.sin(self.cycle),
        )


class Dolly(DepthScene):
    """推轨变焦：希区柯克变焦效果（参考官方 presets）"""

    def update(self):
        self.state.height = 0.30
        self.state.steady = 0.35
        self.state.focus = 0.35
        self.state.zoom = 0.95
        self.state.isometric = 0.5 * (1.0 - math.cos(self.cycle))


class PushOut(DepthScene):
    """退出：从照片深处缓缓退回照片表面（结尾落幅用）"""

    def update(self):
        t = min(max(self.tau, 0.0), 1.0)
        e = smoothstep(t)
        self.state.height = 0.70 * (1.0 - e) + 0.05
        self.state.zoom = 0.80 + 0.20 * e
        self.state.isometric = 0.50 * (1.0 - e)
        self.state.steady = 0.30


PRESETS = {
    "fly-in": FlyIn,
    "sway": Sway,
    "circle": Circle,
    "dolly": Dolly,
    "push-out": PushOut,
}


# ---------------------------------------------------------------------- 工具 #

def cover_resize(im: Image.Image, w: int, h: int) -> Image.Image:
    """裁剪到目标宽高比（居中、cover），避免拉伸变形"""
    ar, cur = w / h, im.width / im.height
    if cur > ar:  # 太宽 -> 裁左右
        nw = round(h * ar)
        x = (im.width - nw) // 2
        im = im.crop((x, 0, x + nw, im.height))
    elif cur < ar:  # 太高 -> 裁上下
        nh = round(w / ar)
        y = (im.height - nh) // 2
        im = im.crop((0, y, im.width, y + nh))
    return im.resize((w, h), Image.LANCZOS)


def main() -> None:
    ap = argparse.ArgumentParser(description="照片 -> 3D 视差视频（L1 管线）")
    ap.add_argument("image", help="输入照片路径")
    ap.add_argument("-o", "--out", default=None, help="输出视频路径（默认 output/<图名>_<运动>.mp4）")
    ap.add_argument("-m", "--motion", default="fly-in", choices=sorted(PRESETS), help="相机运动")
    ap.add_argument("-t", "--time", type=float, default=6.0, help="时长（秒）")
    ap.add_argument("-r", "--resolution", default="1280x720", help="分辨率，如 1280x720")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--quality", type=float, default=80.0, help="渲染质量 0-100")
    ap.add_argument("--motion-blur", type=int, default=0,
                    help="帧混合运动模糊帧数（0=关）。建议配 --fps 60 用 3："
                         "快速段产生速度线，静止段模糊自动消失")
    args = ap.parse_args()

    w, h = (int(v) for v in args.resolution.lower().split("x", 1))
    im = cover_resize(Image.open(args.image).convert("RGB"), w, h)

    out = Path(args.out) if args.out else Path("output") / f"{Path(args.image).stem}_{args.motion}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)

    scene = PRESETS[args.motion]()
    scene.input(image=im)
    scene.main(render=True, output=str(out), width=w, height=h,
               fps=args.fps, time=args.time, quality=args.quality)

    if args.motion_blur > 0:
        import imageio_ffmpeg
        import shutil
        import subprocess
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        tmp = out.with_name(out.stem + "_mb.mp4")
        vf = f"tmix=frames={args.motion_blur}"
        if args.fps >= 60:  # 高帧率渲染 -> 混合后降帧，模糊更顺滑
            vf += ",fps=30"
        subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(out),
                        "-vf", vf, "-c:v", "libx264", "-preset", "medium",
                        "-crf", "18", "-pix_fmt", "yuv420p", str(tmp)], check=True)
        shutil.move(tmp, out)
        print(f"运动模糊已应用: tmix={args.motion_blur}")

    print(f"完成: {out}")


if __name__ == "__main__":
    main()
