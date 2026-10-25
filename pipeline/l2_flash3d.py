#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
L2 单图 3D 场景推理（Flash3D + gsplat，Windows/4060 8G 适配版）

与上游 evaluate.py 的差异（本机约束下的工程适配，均为我们自己的调用层）：
- 渲染不经过 diff_gaussian_rasterization（需本机编译 CUDA 扩展），改为直接用
  gsplat.rasterization 渲染 outputs 里的高斯（官方 win 轮子，pt22cu118）
- 输入按 datasets/re10k 的约定手工构造：384x256 -> Pad(32) -> 448x320, [0,1]
- 相机轨迹自研：绕场景中心小幅环绕 + 缓入推进（对齐成片镜头语言）

用法（.venv-3d 环境）：
    .venv-3d/Scripts/python.exe pipeline/l2_flash3d.py assets/photos/pexels/xxx.jpg -o output/l2_test.mp4
"""
import argparse
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
import torchvision.transforms as T

PROJECT = Path(__file__).resolve().parents[1]
F3D = PROJECT / "third_party" / "Flash3D"

# 离线/镜像环境先于一切（torch.hub、huggingface_hub）
os.environ.setdefault("TORCH_HOME", str(PROJECT / "models" / "torch_hub"))
os.environ.setdefault("HF_HOME", str(PROJECT / "models" / "hf-3d"))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

sys.path.insert(0, str(F3D))


def build_config():
    """按 evaluate.sh 的覆盖项组装 hydra 配置，但关闭其渲染路径（我们自己渲）"""
    from omegaconf import OmegaConf

    base = OmegaConf.load(F3D / "configs" / "config.yaml")
    model = OmegaConf.load(F3D / "configs" / "model" / "gaussian.yaml")
    model.depth = OmegaConf.load(F3D / "configs" / "model" / "depth" / "unidepth.yaml")
    model.backbone = OmegaConf.load(F3D / "configs" / "model" / "backbone" / "resnet.yaml")
    dataset = OmegaConf.load(F3D / "configs" / "dataset" / "re10k.yaml")
    cfg = OmegaConf.merge(base, OmegaConf.create({"model": model, "dataset": dataset}))
    # experiment=layered_re10k 的关键覆盖（其余与训练无关）
    cfg.model.name = "unidepth"
    cfg.model.renderer_w_pose = True
    cfg.model.depth_cond = True
    cfg.model.gaussians_per_pixel = 2
    cfg.model.max_depth = 20.0
    cfg.model.depth_scale = 0.1
    cfg.model.xyz_scale = 0.2
    cfg.model.opacity_scale = 1.0
    cfg.model.scale_with_depth = False
    cfg.model.depth.version = "v1"
    # 关闭上游渲染/GT 位姿路径：forward 只出高斯，渲染由本脚本用 gsplat 完成
    cfg.model.gaussian_rendering = False
    cfg.train.use_gt_poses = False
    cfg.train.scale_pose_by_depth = False
    # BackprojectDepth 按 batch_size*gpp 预建像素坐标，单图推理必须为 1
    cfg.data_loader.batch_size = 1
    return cfg


def load_model(cfg, device):
    from models.model import GaussianPredictor

    model = GaussianPredictor(cfg)
    ckpt_path = F3D / "exp" / "re10k_v2" / "checkpoints" / "model_re10k_v2.pth"
    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    state = ckpt.get("state_dict", ckpt)
    # EMA 包装时键带 ema_model. 前缀；去掉后与模型对齐
    if any(k.startswith("ema_model.") for k in state):
        state = {k[len("ema_model."):]: v for k, v in state.items() if k.startswith("ema_model.")}
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[ckpt] missing={len(missing)} unexpected={len(unexpected)}")
    if missing:
        print("  missing 示例:", missing[:5])
    if unexpected:
        print("  unexpected 示例:", unexpected[:5])
    return model.to(device).eval()


@torch.no_grad()
def run(args) -> None:
    device = "cuda"
    cfg = build_config()
    model = load_model(cfg, device)

    # ---- 输入构造（对齐 datasets/re10k.py 约定）----
    from PIL import Image

    W, H, PAD = 384, 256, 32
    tf = T.Compose([T.Resize((H, W)), T.Pad(PAD), T.ToTensor()])
    img = Image.open(args.image).convert("RGB")
    x = tf(img)[None].to(device)  # (1,3,320,448) [0,1]
    inputs = {("color_aug", 0, 0): x, ("color", 0, 0): x}

    print("[infer] 前向中（UniDepth ViT-L + ResNet 解码）…", flush=True)
    t0 = time.time()
    outputs = model(inputs)
    torch.cuda.synchronize()
    print(f"[infer] 完成 {time.time()-t0:.1f}s | 峰值显存 {torch.cuda.max_memory_allocated()/1e9:.2f}GB")

    # ---- 高斯整理：相机坐标系（上下文相机=世界原点, OpenCV 约定）----
    from einops import rearrange

    n_gpp = cfg.model.gaussians_per_pixel
    means = rearrange(outputs["gauss_means"], "(b n) c l -> (b n l) c", n=n_gpp)[:, :3].float()
    opacity = rearrange(outputs["gauss_opacity"], "(b n) c h w -> (b n h w) c", n=n_gpp).squeeze(-1).float().clamp(0, 1)
    scales = rearrange(outputs["gauss_scaling"], "(b n) c h w -> (b n h w) c", n=n_gpp).float().clamp(min=1e-6)
    rot_xyzw = rearrange(outputs["gauss_rotation"], "(b n) c h w -> (b n h w) c", n=n_gpp).float()
    quats = rot_xyzw[:, [3, 0, 1, 2]]  # xyzw -> wxyz（gsplat 约定，见 save_ply 的转换）
    quats = quats / (quats.norm(dim=-1, keepdim=True) + 1e-8)
    dc = rearrange(outputs["gauss_features_dc"], "(b n) c h w -> (b n h w) () c", n=n_gpp).float()
    rest = rearrange(outputs["gauss_features_rest"], "(b n) (s c) h w -> (b n h w) s c", s=3, c=3, n=n_gpp).float()
    sh = torch.cat([dc, rest], dim=1)  # (N, 1+3, 3)：SH 度 1 共 4 系数
    print(f"[gauss] N={means.shape[0]} | 深度范围 "
          f"{means[:,2].min():.2f}~{means[:,2].max():.2f} 中位 {means[:,2].median():.2f}")

    K = outputs[("K_src", 0)][0].float()  # (3,3) 对应 448x320 输入
    print(f"[K] fx={K[0,0]:.1f} fy={K[1,1]:.1f} cx={K[0,2]:.1f} cy={K[1,2]:.1f}")

    # ---- 自研相机轨迹：绕场景中心环绕扫摆 + 缓入推进 ----
    d = means[:, 2].median().item()
    frames, fps = [], 30
    N_FRAMES = int(args.time * fps)

    def ease(t):
        return t * t * (3 - 2 * t)

    viewmats = []
    for i in range(N_FRAMES):
        t = i / max(N_FRAMES - 1, 1)
        yaw = math.radians(args.yaw) * math.sin(t * math.pi * 2 * 0.5)  # 一个往返
        push = 1.0 - 0.28 * ease(t) * math.sin(min(t * 1.25, 1.0) * math.pi)  # 中段推进再收回
        cy_, sy_ = math.cos(yaw), math.sin(yaw)
        R = torch.tensor([[cy_, 0, sy_], [0, 1, 0], [-sy_, 0, cy_]], device=device)
        C = torch.tensor([0.0, 0.0, d], device=device)
        tvec = C - R @ (C * push)
        w2c = torch.eye(4, device=device)
        w2c[:3, :3] = R
        w2c[:3, 3] = tvec
        viewmats.append(w2c)
    viewmats = torch.stack(viewmats)

    # ---- gsplat 渲染（分块防显存峰值）----
    from gsplat import rasterization

    Hout, Wout = x.shape[2], x.shape[3]
    bg = torch.tensor(cfg.model.bg_colour, device=device, dtype=torch.float32)
    for i in range(0, N_FRAMES, 8):
        chunk = viewmats[i:i + 8]
        Ks = K[None].expand(len(chunk), 3, 3).contiguous()
        colors, _, _ = rasterization(
            means, quats, scales, opacity, sh,
            viewmats=chunk, Ks=Ks, width=Wout, height=Hout,
            near_plane=cfg.dataset.znear, far_plane=cfg.dataset.zfar,
            sh_degree=cfg.model.max_sh_degree, backgrounds=bg[None].expand(len(chunk), 3),
            render_mode="RGB",
        )
        for c in colors:
            frames.append((c.clamp(0, 1).cpu().numpy() * 255).astype("uint8").transpose(1, 2, 0))
    print(f"[render] {len(frames)} 帧 @ {Wout}x{Hout} | 峰值显存 {torch.cuda.max_memory_allocated()/1e9:.2f}GB")

    # ---- 编码 mp4 ----
    import imageio_ffmpeg
    import numpy as np

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".npy.mp4" if False else ".tmp.mp4")
    wr = subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{Wout}x{Hout}", "-r", str(fps), "-i", "-",
         "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", str(tmp)],
        stdin=subprocess.PIPE)
    for f in frames:
        wr.stdin.write(f.tobytes())
    wr.stdin.close()
    wr.wait()
    tmp.rename(out)
    print(f"[done] {out}（时长 {len(frames)/fps:.1f}s）")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("-o", "--out", default=str(PROJECT / "output" / "l2_flash3d.mp4"))
    ap.add_argument("--time", type=float, default=6.0)
    ap.add_argument("--yaw", type=float, default=14.0, help="环绕半角（度）")
    a = ap.parse_args()
    run(a)
