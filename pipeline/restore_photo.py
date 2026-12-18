#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
《走进一张照片》 W2 管线 · 老照片修复 + 上色

默认只跑 color（上色）阶段；faces（GFPGAN 人脸修复）是按需可选阶段（--stage all）：
E052（10 图 × 7 退化 = 70 条件）实测：修复只改人脸（0.21–5.71% 像素），
对 12 项上色指标无系统性增益（Holm 校正后无一显著），但耗时 +38%；
仅当需要人脸近景/放大/成片特写时才开。无脸素材（如街景）修复不改像素却仍耗时。

流程（--stage all 按此顺序，各阶段以子进程隔离——GFPGAN 用的 pip 版 basicsr
与 DDColor 自带的 vendored basicsr 不能共存于同一进程）：
    faces : [可选] GFPGAN v1.4 人脸修复/增强（黑白照可直接处理；无人脸自动跳过）
    color : [默认] DDColor 上色（只对灰度图生效；彩色图原样通过）

用法：
    python pipeline/restore_photo.py <照片...>                      # 默认只上色（--stage color）
    python pipeline/restore_photo.py <照片...> --stage all          # 可选：先修复人脸再上色（耗时 +38%）
    python pipeline/restore_photo.py <照片> --input-size 512
    python pipeline/restore_photo.py <深褐调照片> --force           # 强制上色 sepia 老照片
    python pipeline/restore_photo.py <照片> --saturation 1.15       # 饱和度增强（推荐值）
    python pipeline/restore_photo.py <高反差sepia照片> --force --prep clahe
                                                                    # 上色前做 CLAHE 对比度归一化
    python pipeline/restore_photo.py <历史人像> --ckpt paper            # paper 权重（自动 ab 增益 5，见 E021）
    python pipeline/restore_photo.py <历史人像> --ckpt paper --ab-gain 3  # 手动指定色度增益
    python pipeline/restore_photo.py <照片> --ckpt paper             # 换权重：paper 极保守/artistic 饱和
    python pipeline/restore_photo.py <照片> --gate                   # 置信度门控：低置信区不强猜
    python pipeline/restore_photo.py <深色衣物人像> --dark-boost 2.2  # 暗部补色：黑长衫/制服不再"上完还是黑"
    python pipeline/restore_photo.py <照片> --neutral-high            # 高光中性化：纠正白墙/天空被上黄的全局偏色
    python pipeline/restore_photo.py <黄脸人像> --face-parse          # 人脸解析约束：皮肤/唇色相旋向先验（见 E036）
    python pipeline/restore_photo.py <低清人像> --face-blend 0.85     # 修复与原图混合，缓解蜡像感（见 E038）

输出：<原名>_color.jpg（上色后，默认全链路最终产物）；
      --stage all 时先输出 <原名>_restored.jpg（修复后），最终产物为 <原名>_restored_color.jpg
注：读写图片走 np.fromfile/imdecode——cv2.imread/imwrite 在 Windows 上不支持
    中文等非 ASCII 路径（会静默返回 None / 不落盘），本项目工作区为中文路径，必须兼容。
模型：models/gfpgan/GFPGANv1.4.pth
     models/ddcolor/ddcolor_{modelscope,paper,artistic}.bin（--ckpt 选择，默认 modelscope）
     （缺失时 color/faces 阶段会给出下载提示）
"""
import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from argparse import BooleanOptionalAction

PROJECT = Path(__file__).resolve().parents[1]
DDCOLOR_DIR = PROJECT / "third_party" / "DDColor"
GFPGAN_MODEL = PROJECT / "models" / "gfpgan" / "GFPGANv1.4.pth"
DDCOLOR_MODELS = {
    # 三个官方权重结构相同（convnext-l + MultiScaleColorDecoder，均 512 训练），
    # 但训练数据不同，对"看不懂的区域"回退到的颜色先验不同（见 E016）：
    #   modelscope 人脸友好，但全局偏黄、无细节区乱涂（原默认）
    #   paper      极保守，几乎淡彩——宁可不上色也不出错
    #   artistic   饱和度高，街景/建筑最接近真实
    "modelscope": PROJECT / "models" / "ddcolor" / "ddcolor_modelscope.bin",
    "paper": PROJECT / "models" / "ddcolor" / "ddcolor_paper.bin",
    "artistic": PROJECT / "models" / "ddcolor" / "ddcolor_artistic.bin",
}
DDCOLOR_MODEL = DDCOLOR_MODELS["modelscope"]

# 感知补偿参数（E024）：暗部色度放大曲线 + 高光中性化
DARK_L = 100.0      # L 低于此值才开始补色（0~255）
DARK_P = 1.2        # 曲线陡度：越大越集中在最暗处
DARK_CMAX = 42.0    # 色度上限（Lab 色度单位），防止暗部被放大成紫红块
HI_L = 200.0        # 高光中性化起点
HI_KEEP = 0.35      # 高光区保留的色度比例
HI_AREA_MAX = 0.35  # 高光面积占比超过它就按面积线性减弱（见 _post_ab）
HI_AREA_MIN = 0.25  # 减弱下限


def read_image(path) -> "np.ndarray | None":
    """读图片（兼容中文路径：cv2.imread 在 Windows 上不支持非 ASCII 路径）"""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def write_image(path, img, quality: int = 95) -> None:
    """写图片（兼容中文路径：cv2.imwrite 同理不支持，走 imencode + tofile）"""
    ext = Path(path).suffix or ".jpg"
    ok, buf = cv2.imencode(ext, img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"图像编码失败: {path}")
    buf.tofile(str(path))


def auto_input_size(paths: list[Path], big_threshold: int = 1000) -> int:
    """按批次内最大图自动选择 input_size。

    依据 E008：≥1000px 的大图用 768（colorfulness 41 vs 512 档的 32），
    中小图用 512。混合批次取最大图的档位。
    """
    max_dim = 0
    for p in paths:
        img = read_image(p)
        if img is not None:
            max_dim = max(max_dim, max(img.shape[:2]))
    size = 768 if max_dim >= big_threshold else 512
    print(f"[自动] 批次最大边长 {max_dim}px -> input_size={size}"
          f"（≥{big_threshold}px 用 768，见实验 E008）")
    return size


def adjust_saturation(img: np.ndarray, factor: float) -> np.ndarray:
    """HSV 空间饱和度增强（factor=1.0 时调用方直通不做处理）。

    依据 E010：×1.15 改善 DDColor 的淡彩感且不动结构（SSIM 不变）。
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * factor, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def preprocess(img: np.ndarray, prep: str = "none") -> np.ndarray:
    """上色前的输入预处理（默认 none 直通）。

    依据 E012（3 张 sepia 对照）：
      none  : 原始输入（默认，绝大多数场景最优）
      gray  : 先转灰度——实测与 none 近乎等价（约 ±1 colorfulness），一般不必用
      clahe : LAB 的 L 通道 CLAHE 局部对比度归一化——
              对"高反差 + 深色调 + 低细节"的 sepia 老照片有效：
              1920_02 的 colorfulness 从 81 → 44（回到自然区间），
              背景大片橙黄渐变消失；代价是颗粒/噪点被一并放大（lap_var 80→355）。
    """
    if prep == "none":
        return img
    if prep == "gray":
        return cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    if prep == "clahe":
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        return cv2.cvtColor(cv2.merge([clahe.apply(l), a, b]), cv2.COLOR_LAB2BGR)
    raise ValueError(f"未知预处理模式: {prep}")


def is_grayscale(img: np.ndarray) -> bool:
    """三通道方差极小视为灰度图（老照片判断）。

    注意：深褐调(sepia)老照片 R-B 差可达 8~40，会被判为"彩色"而跳过——
    需要重新上色时用 --force 绕过本检测。
    """
    if img.ndim < 3 or img.shape[2] < 3:
        return True
    diff = img[:, :, 2].astype(int) - img[:, :, 0].astype(int)
    return float(np.abs(diff).mean()) < 4.0


# ------------------------------------------------------------------ faces 阶段 #

def stage_faces(paths: list[Path], upscale: int = 1, blend: float = 1.0) -> None:
    """人脸修复阶段

    blend < 1.0 时把修复结果与原图按比例混合（R009 / E038）。用途是压 GFPGAN
    在低清历史照片上的"蜡像感"：它会把皮肤纹理与胶片颗粒一起抹平。
    因为 paste_back 只替换人脸区域、背景本就是原图，所以直接对整图做 alpha
    混合等价于"只混合人脸"，不需要额外的人脸掩码。

    注意：GFPGANer.enhance 的 weight 参数**不是**图像混合系数（那是 StyleGAN
    解码器的风格混合权重），不能拿来代替本参数。
    """
    from gfpgan import GFPGANer

    if not GFPGAN_MODEL.exists():
        sys.exit(f"缺少 GFPGAN 权重 {GFPGAN_MODEL}\n"
                 "下载：https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth")
    restorer = GFPGANer(model_path=str(GFPGAN_MODEL), upscale=upscale,
                        arch="clean", channel_multiplier=2, bg_upsampler=None)
    for p in paths:
        img = read_image(p)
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
        elif blend < 1.0:
            restored = (restored.astype(np.float32) * blend
                        + img.astype(np.float32) * (1.0 - blend)
                        ).round().clip(0, 255).astype(np.uint8)
        write_image(out, restored)
        print(f"[完成] {p.name} -> {out.name}")


# ------------------------------------------------------------------ color 阶段 #

def _gray_rgb_for_model(img_bgr: np.ndarray, size: int) -> np.ndarray:
    """复刻 DDColor 管线第 3 步：resize -> Lab 取 L -> 令 a=b=0 -> RGB（纯灰输入）"""
    im = (img_bgr / 255.0).astype(np.float32)
    r = cv2.resize(im, (size, size))
    l = cv2.cvtColor(r, cv2.COLOR_BGR2Lab)[:, :, :1]
    return cv2.cvtColor(np.concatenate((l, np.zeros_like(l), np.zeros_like(l)), -1),
                        cv2.COLOR_LAB2RGB)


def colorize_gated(model, img: np.ndarray, input_size: int, device,
                   torch, F, k: float = 1.0, sat_drop: float = 0.6,
                   dark_k: float = 0.0, neutral_high: bool = False):
    """置信度门控上色（E017/E018）

    4 路推理（input_size / 768 × 原图 / 镜像）的 ab 逐像素离散度 = 不确定性。
    高置信区（人脸等）保持模型原判；低置信区（过曝的手、空背景）向邻域低频均值
    收缩并降饱和 —— 不硬猜，避免出现亮黄块这种"确定的错"。
    """
    h, w = img.shape[:2]
    ab_list = []
    with torch.inference_mode():
        for size in sorted({input_size, 768}):
            g = _gray_rgb_for_model(img, size)
            for flip in (False, True):
                x = g[:, ::-1, :] if flip else g
                t = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))) \
                         .float().unsqueeze(0).to(device)
                a = model(t).cpu()
                if flip:
                    a = torch.flip(a, [3])
                ab_list.append(F.interpolate(a, size=(h, w), mode="bilinear",
                                             align_corners=False)[0])
    stack = torch.stack(ab_list, 0).numpy()
    ab = stack.mean(0)
    std = stack.std(0).mean(0)

    ab_img = ab.transpose(1, 2, 0).astype(np.float32)
    ab_low = cv2.GaussianBlur(ab_img, (0, 0), sigmaX=max(h, w) / 40.0)
    lo, hi = np.percentile(std, [55, 92])
    g_w = np.clip((std - lo) / (hi - lo + 1e-6), 0, 1).astype(np.float32)

    ab_k = ab_img * (1 - g_w[..., None] * k) + ab_low * (g_w[..., None] * k)
    keep = 1 - sat_drop * g_w
    ab_final = ab_low * keep[..., None] + (ab_k - ab_low) * keep[..., None]

    orig_l = cv2.cvtColor((img / 255.0).astype(np.float32), cv2.COLOR_BGR2Lab)[:, :, :1]
    if dark_k or neutral_high:
        ab_final = _post_ab(ab_final, orig_l[:, :, 0], dark_k, neutral_high)
    lab = np.concatenate((orig_l, ab_final), -1)
    out = (cv2.cvtColor(lab, cv2.COLOR_LAB2BGR) * 255).round().astype(np.uint8)
    # ab_list[0] = 原尺寸单路推理，即**门控之前模型对这张图的直接判断**。
    # 零成本拿到这个基准，--skin-c 才能把"被门控压掉的那部分彩度"精确还回去。
    ab_ref = ab_list[0].numpy().transpose(1, 2, 0).astype(np.float32)
    return out, ab_ref


def _post_ab(ab: np.ndarray, l_lab: np.ndarray, dark_k: float = 0.0,
             neutral_high: bool = False) -> np.ndarray:
    """ab 空间的感知补偿（E023/E024）—— 只动色度，不动 L 与结构

    为什么需要：暗部（L 32~64）其实拿到了 ab 预测，但同样大小的 ab 位移在
    L≈40 的深色上**视觉上不可见**——深色长衫因此"上完色还是黑的"。实测
    1920 肖像暗部占 46% 面积，|ab|=13.2，出图后肉眼仍读作灰。

    dark_k         按 L 递减放大色度（保色相），L 越低放大越多，L≥DARK_L 完全不作用；
                   传最大倍数（推荐 2.2），0 表示关闭。
    neutral_high   高光区（L>HI_L）压色度：人眼以最亮点为白参考，白墙/天空被上成
                   黄色会让整张照片"整体偏黄"，这是白平衡问题，不是上色问题。

    l_lab 是 OpenCV 对 float32 图像算出的 Lab 的 L 分量，**取值 0~100**
    （8 位图像才是 0~255——这里踩过坑：按 0~255 判断会让阈值永不命中）。
    """
    L = np.asarray(l_lab, np.float32) * 2.55
    a = ab[:, :, 0].astype(np.float32)
    b = ab[:, :, 1].astype(np.float32)
    if dark_k and dark_k > 1.0:
        C = np.sqrt(a ** 2 + b ** 2) + 1e-6
        hue = np.arctan2(b, a)
        t = np.clip((DARK_L - L) / DARK_L, 0, 1) ** DARK_P
        C = np.minimum(C * (1.0 + (dark_k - 1.0) * t), np.maximum(C, DARK_CMAX))
        a, b = C * np.cos(hue), C * np.sin(hue)
    if neutral_high:
        C = np.sqrt(a ** 2 + b ** 2) + 1e-6
        hue = np.arctan2(b, a)
        t = np.clip((L - HI_L) / (255.0 - HI_L), 0, 1)
        # 面积自适应（E049）：高调老照片（sepia/高调人像）的 L>200 区域就是**主体本身**
        # 而不是过曝。实测 1936 sepia 图 L 中位数就有 225、L>200 占 66.3%，固定阈值一刀切
        # 会把整张图打成灰（灰区占比 12% → 46%）。按高光面积占比线性减弱强度。
        hi_frac = float((L > HI_L).mean())
        area_w = 1.0
        if hi_frac > HI_AREA_MAX:
            area_w = max(HI_AREA_MIN,
                         1.0 - (hi_frac - HI_AREA_MAX) / (1.0 - HI_AREA_MAX)
                         * (1.0 - HI_AREA_MIN))
        C = C * (1.0 - (1.0 - HI_KEEP) * t * area_w)
        a, b = C * np.cos(hue), C * np.sin(hue)
    return np.stack([a, b], -1)


def colorize_gain(model, img: np.ndarray, input_size: int, device,
                  torch, F, gain: float, dark_k: float = 0.0,
                  neutral_high: bool = False) -> np.ndarray:
    """色度增益上色（E021）+ 感知补偿（E024）

    与 ColorizationPipeline.process 完全同构，区别是把 ab 乘以 gain、并可做暗部补色/高光中性化。

    为什么需要：ddcolor_paper 权重的 ab 输出幅度只有 modelscope 的 1/8~1/12
    （|ab| 1.43 vs 17.64），直接出图在历史人像上近乎纯灰 —— 表现为"上色了但看不出"。
    乘 3~5 倍后，其色相结构（衣服深色、手浅色、背景中性）比 modelscope 更可信。
    """
    h, w = img.shape[:2]
    g = _gray_rgb_for_model(img, input_size)
    x = torch.from_numpy(np.ascontiguousarray(g.transpose(2, 0, 1))).float().unsqueeze(0).to(device)
    with torch.inference_mode():
        ab = model(x).cpu()
    ab = F.interpolate(ab, size=(h, w), mode="bilinear", align_corners=False)[0]
    ab = ab.numpy().transpose(1, 2, 0).astype(np.float32) * gain
    orig_l = cv2.cvtColor((img / 255.0).astype(np.float32), cv2.COLOR_BGR2Lab)[:, :, :1]
    if dark_k or neutral_high:
        ab = _post_ab(ab, orig_l[:, :, 0], dark_k, neutral_high)
    lab = np.concatenate((orig_l, np.clip(ab, -127.0, 127.0)), -1)
    return (cv2.cvtColor(lab, cv2.COLOR_LAB2BGR) * 255).round().astype(np.uint8)


# ------------------------------------------------------- 人脸解析语义约束（R010） #

# CelebAMask-HQ 19 类。注意 parsenet 在低质量历史人像上会把"头发+衣领"
# 判成 hat（hair 恒为 0），所以 hat 与 hair 合组，不按字面理解成帽子。
_PARSE_GROUPS = {
    "skin": [1, 10, 7, 8, 14],   # skin, nose, l_ear, r_ear, neck
    "lip": [12, 13],             # u_lip, l_lip
}
_PARSE_TEMPLATE_5 = np.array(
    [[192.98138, 239.94708], [318.90277, 240.1936], [256.63416, 314.01935],
     [201.26117, 371.41043], [313.08905, 371.15118]], dtype=np.float32)
HUE_SKIN = 52.0    # 肤色先验色相角（度）。实测黄脸照片会落在 75~85°
HUE_LIP = 18.0     # 唇色先验色相角


class _FaceParser:
    """离线人脸解析（facexlib + gfpgan/weights 里的 parsenet）

    必须在 512x512 对齐人脸上推理 —— parsenet 的训练域就是那个，
    直接整图或未 resize 地送入会得到完全错乱的类别。
    """

    def __init__(self, weights_dir: Path, device):
        from facexlib.detection import init_detection_model
        from facexlib.parsing import init_parsing_model
        self.det = init_detection_model("retinaface_resnet50", half=False,
                                        model_rootpath=str(weights_dir))
        self.par = init_parsing_model(model_name="parsenet", device=device,
                                      model_rootpath=str(weights_dir))
        self.dev = device

    def masks(self, img: np.ndarray, torch_module, score: float = 0.5):
        """返回 {group: float32 掩码(H,W) in [0,1]} 与可用人脸数"""
        torch = torch_module
        H, W = img.shape[:2]
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(self.dev)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(self.dev)
        with torch.inference_mode():
            bbs = self.det.detect_faces(img, score, 0.9)
        out, n = {}, 0
        if bbs is None or len(bbs) == 0:
            return out, 0
        for bb in bbs:
            x0, y0, x1, y1 = bb[:4]
            fw = x1 - x0
            if fw < 28:            # 太小的脸解析不可信
                continue
            n += 1
            lmk = bb[5:15].reshape(5, 2).astype(np.float32)
            ratio = 1.6
            tmpl = _PARSE_TEMPLATE_5.copy()
            c = np.array([256.0, 256.0], np.float32)
            tmpl = (tmpl - c) * ratio + c
            M = cv2.estimateAffinePartial2D(lmk, tmpl, method=cv2.LMEDS)[0]
            o = int(512 * ratio)
            face = cv2.warpAffine(img, M, (o, o), borderMode=cv2.BORDER_REPLICATE)
            f512 = cv2.resize(face, (512, 512), interpolation=cv2.INTER_LINEAR)
            t = torch.from_numpy(cv2.cvtColor(f512, cv2.COLOR_BGR2RGB)).float() \
                .permute(2, 0, 1).unsqueeze(0).div(255).to(self.dev)
            with torch.inference_mode():
                prob = self.par((t - mean) / std)[0]
            lab = torch.argmax(prob, dim=1)[0].cpu().numpy().astype(np.uint8)
            lab = cv2.resize(lab, (o, o), interpolation=cv2.INTER_NEAREST)
            inv = cv2.invertAffineTransform(M)
            k = max(3, int(fw * 0.07) | 1)
            for g, ids in _PARSE_GROUPS.items():
                m = np.isin(lab, ids).astype(np.float32)
                if m.sum() == 0:
                    continue
                mw = cv2.warpAffine(m, inv, (W, H), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                mw = cv2.GaussianBlur(np.clip(mw, 0, 1), (k, k), 0)
                out[g] = np.maximum(out.get(g, np.zeros((H, W), np.float32)), mw)
        return out, n


def apply_parse_constraints(bgr: np.ndarray, masks: dict, mix: float = 1.0) -> np.ndarray:
    """把面部皮肤/唇的色相旋向先验，彩度与 L 原样保留

    只改色相是有意的：彩度一旦被抬高，原有的色彩层次（额头偏黄、脸颊偏红）
    会被抹平，肉眼读作"塑料感"（E036 首版的失败原因）。

    眼部**不做**任何处理：实测把眼区色度归零后会变成中性灰，而中性灰夹在
    暖色皮肤里会被同时对比读成青蓝色，比原来的微黄更刺眼（E036 结论）。

    量纲：与 colorize_gain 一致走 float32 [0,1] 输入，此时 Lab 的 L∈[0,100]、
    a/b 是**真实值**（无 +128 偏置）。用 uint8 输入会走另一套量纲（L∈[0,255]、
    a/b 带偏置且只有 256 级），往返一次的量化误差可达 ±9 个码值。
    """
    lab = cv2.cvtColor((bgr / 255.0).astype(np.float32), cv2.COLOR_BGR2Lab)
    L = lab[:, :, 0]
    a = lab[:, :, 1].copy()
    b = lab[:, :, 2].copy()
    C = np.sqrt(a * a + b * b) + 1e-6
    h = np.arctan2(b, a)

    for group, target in (("skin", HUE_SKIN), ("lip", HUE_LIP)):
        if group not in masks:
            continue
        m = np.clip(masks[group] * mix, 0, 1)
        tgt = np.deg2rad(target)
        d = (tgt - h + np.pi) % (2 * np.pi) - np.pi
        h2 = h + d * m
        an, bn = C * np.cos(h2), C * np.sin(h2)
        a = a + (an - a) * m
        b = b + (bn - b) * m

    out = cv2.cvtColor(np.stack([L, a, b], -1), cv2.COLOR_Lab2BGR)
    return (np.clip(out, 0, 1) * 255).round().astype(np.uint8)


def apply_skin_chroma(bgr: np.ndarray, masks: dict, k: float,
                      ab_ref: "np.ndarray | None" = None) -> np.ndarray:
    """把皮肤/唇被门控压掉的彩度还回去（色相不变），最多放大 k 倍

    背景：--gate 在低置信区收缩色度，对衣服/背景是净收益，但皮肤也会被压淡。
    E049c 实测**方向并不统一**：双人军装照皮肤 C* 29.49 → 17.18（−42%），
    单人像 18.50 → 19.84（反而升高）。所以固定系数或固定目标值都不行 ——
    无条件乘 1.3 会把本来就正常的单人像推到 25.19（超出厂 36%）。

    正确做法：**拿门控之前那一路的 ab 当基准**（`colorize_gated` 的 ab_list[0]，
    零额外开销），只在皮肤区把彩度补到 min(基准, 当前×k)。于是
      - 门控没压过的皮肤：基准≈当前 → 不动，天然不会过冲；
      - 被门控压掉的皮肤：补回被压掉的那部分，且最多补 k 倍。
    没开门控时没有"被压掉"的量，函数直接返回原图。
    """
    if k <= 1.0 or ab_ref is None:
        return bgr
    m = np.zeros(bgr.shape[:2], np.float32)
    for g in ("skin", "lip"):
        if g in masks:
            m = np.maximum(m, masks[g])
    if m.max() <= 0:
        return bgr
    lab = cv2.cvtColor((bgr / 255.0).astype(np.float32), cv2.COLOR_BGR2Lab)
    L, a, b = lab[:, :, 0], lab[:, :, 1].copy(), lab[:, :, 2].copy()
    C = np.sqrt(a * a + b * b) + 1e-6
    C_ref = np.sqrt(ab_ref[:, :, 0] ** 2 + ab_ref[:, :, 1] ** 2) + 1e-6
    tgt = np.minimum(C_ref, C * k)
    s = tgt / C
    s = 1.0 + (s - 1.0) * np.clip(m, 0, 1)
    a, b = a * s, b * s
    out = cv2.cvtColor(np.stack([L, a, b], -1), cv2.COLOR_Lab2BGR)
    return (np.clip(out, 0, 1) * 255).round().astype(np.uint8)


def stage_color(paths: list[Path], input_size: "int | None" = None,
                force: bool = False, saturation: float = 1.0,
                prep: str = "none", ckpt: str = "modelscope",
                gate: bool = False, ab_gain: "float | None" = None,
                dark_k: float = 0.0, neutral_high: bool = False,
                face_parse: bool = False, face_parse_mix: float = 1.0,
                skin_c: float = 1.0) -> None:
    model_path = DDCOLOR_MODELS.get(ckpt, DDCOLOR_MODELS["modelscope"])
    if not model_path.exists():
        sys.exit(f"缺少 DDColor 权重 {model_path}\n"
                 f"下载：https://hf-mirror.com/piddnad/ddcolor_{ckpt}/resolve/main/pytorch_model.bin")
    # DDColor 的 vendored basicsr 必须先于 pip basicsr 入栈 —— 本阶段独占进程
    sys.path.insert(0, str(DDCOLOR_DIR))
    import torch
    import torch.nn.functional as F
    from ddcolor import DDColor, ColorizationPipeline, build_ddcolor_model

    # paper 权重的 ab 幅度只有 modelscope 的 ~1/10，不放大等于没上色（E021）
    if ab_gain is None:
        ab_gain = 5.0 if ckpt == "paper" else 1.0
        if ckpt == "paper":
            print("[提示] paper 权重默认启用 --ab-gain 5（否则输出近乎纯灰，见 E021）")
    if gate and ab_gain != 1.0:
        sys.exit("--gate 与 --ab-gain 不能同时使用：门控已在 ab 空间做重加权")

    if input_size is None:
        input_size = auto_input_size(paths)
    if gate and input_size != 512:
        # 门控路径必须钉在 512：DDColor 三套权重的训练分辨率都是 512，>512 属 OOD
        # （E049 实测：批次里有大图时 auto 会跳 768，输出出现整片彩色噪点；
        #   而且 colorize_gated 的 4 路是 sorted({input_size, 768})，
        #   input_size=768 时退化成 2 路，门控直接失效）。
        # 768 只作为门控 4 路里的多尺度信号参与离散度计算，不作主推理尺寸。
        print(f"[钉住] --gate 开启，input_size {input_size} -> 512"
              f"（768+ 属 OOD，见 E049；768 仅作门控多尺度的一路）")
        input_size = 512
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[上色] 设备: {device} | 权重={ckpt} | input_size={input_size}"
          + (" | 门控=开" if gate else "")
          + (f" | ab增益x{ab_gain:g}" if ab_gain != 1.0 else "")
          + (f" | 暗部补色x{dark_k:g}" if dark_k > 1.0 else "")
          + (" | 高光中性化" if neutral_high else "")
          + (f" | 预处理={prep}" if prep != "none" else "")
          + (f" | 饱和度x{saturation}" if saturation != 1.0 else "")
          + (" | 人脸解析约束" if face_parse else ""))
    model = build_ddcolor_model(
        DDColor, model_path=str(model_path), input_size=input_size,
        model_size="large", device=device,
    )
    pipe = ColorizationPipeline(model, input_size=input_size, device=device)
    parser = None
    if face_parse or skin_c > 1.0:
        parser = _FaceParser(PROJECT / "gfpgan" / "weights", device)

    for p in paths:
        img = read_image(p)
        if img is None:
            print(f"[跳过] 读不到 {p}")
            continue
        if not force and not is_grayscale(img):
            print(f"[彩色] {p.name} 已是彩色，跳过上色（--force 可强制处理）")
            continue
        src = preprocess(img, prep)
        ab_ref = None
        if gate:
            out_img, ab_ref = colorize_gated(model, src, input_size, device, torch, F,
                                             dark_k=dark_k, neutral_high=neutral_high)
        elif ab_gain != 1.0 or dark_k > 1.0 or neutral_high:
            out_img = colorize_gain(model, src, input_size, device, torch, F, ab_gain,
                                    dark_k=dark_k, neutral_high=neutral_high)
        else:
            out_img = pipe.process(src)
        if saturation != 1.0:
            out_img = adjust_saturation(out_img, saturation)
        if parser is not None:
            # 在**原始灰度图**上检测，而不是上色后的图（色度会干扰检测）
            masks, n = parser.masks(img, torch)
            if n:
                out_img = apply_parse_constraints(out_img, masks, face_parse_mix)
                if skin_c > 1.0:
                    out_img = apply_skin_chroma(out_img, masks, skin_c, ab_ref)
                print(f"[解析] {p.name}: {n} 张脸，组 {list(masks)}")
            else:
                print(f"[解析] {p.name}: 未检出人脸，跳过")
        out = p.with_name(p.stem + "_color.jpg")
        write_image(out, out_img)
        print(f"[完成] {p.name} -> {out.name}")


# ---------------------------------------------------------------------- 驱动 #

def self_run(stage: str, paths: list[Path], input_size: "int | None" = None,
             force: bool = False, saturation: float = 1.0, prep: str = "none",
             ckpt: str = "modelscope", gate: bool = False,
             ab_gain: "float | None" = None, dark_k: float = 0.0,
             neutral_high: bool = False, face_blend: float = 1.0,
             face_parse: bool = False, face_parse_mix: float = 1.0,
             skin_c: float = 1.0, preset: str = "best") -> None:
    """以子进程重新执行本脚本的单个阶段（隔离 basicsr 冲突）"""
    cmd = [sys.executable, str(Path(__file__).resolve()), "--stage", stage,
           "--preset", preset]
    if input_size is not None:
        cmd += ["--input-size", str(input_size)]
    if force:
        cmd.append("--force")
    if saturation != 1.0:
        cmd += ["--saturation", str(saturation)]
    if prep != "none":
        cmd += ["--prep", prep]
    if ckpt != "modelscope":
        cmd += ["--ckpt", ckpt]
    if gate:
        cmd.append("--gate")
    if ab_gain is not None:
        cmd += ["--ab-gain", str(ab_gain)]
    if dark_k > 1.0:
        cmd += ["--dark-boost", str(dark_k)]
    if neutral_high:
        cmd.append("--neutral-high")
    if face_blend != 1.0:
        cmd += ["--face-blend", str(face_blend)]
    if face_parse:
        cmd.append("--face-parse")
        if face_parse_mix != 1.0:
            cmd += ["--face-parse-mix", str(face_parse_mix)]
    if skin_c > 1.0:
        cmd += ["--skin-c", str(skin_c)]
    cmd += [str(p) for p in paths]
    r = subprocess.run(cmd)
    if r.returncode != 0:
        sys.exit(f"阶段 {stage} 失败")


def main() -> None:
    ap = argparse.ArgumentParser(description="老照片修复+上色管线")
    ap.add_argument("images", nargs="+", help="输入照片（可多张）")
    ap.add_argument("--stage", default="color", choices=["all", "faces", "color"],
                    help="执行阶段：color（默认，只上色）| all（先 faces 人脸修复再上色，"
                         "适用于人脸近景/放大/成片特写；E052 70 条件实测对上色指标无系统增益，"
                         "耗时 +38%%）| faces（只输出修复图）")
    ap.add_argument("--input-size", type=int, default=None,
                    help="DDColor 输入边长（默认自动：≥1000px 用 768，否则 512；见 E008）")
    ap.add_argument("--force", action="store_true",
                    help="强制上色：跳过灰度检测（用于深褐调 sepia 老照片）")
    ap.add_argument("--saturation", type=float, default=1.0,
                    help="饱和度增强倍数（1.0=原始输出；推荐 1.15，见 E010）")
    ap.add_argument("--prep", default="none", choices=["none", "gray", "clahe"],
                    help="上色前输入预处理（默认 none；clahe 用于高反差深色调 sepia，见 E012）")
    ap.add_argument("--ckpt", default="modelscope",
                    choices=list(DDCOLOR_MODELS.keys()),
                    help="DDColor 权重（modelscope 人脸友好/paper 极保守/artistic 街景好，见 E016）")
    ap.add_argument("--gate", action=BooleanOptionalAction, default=None,
                    help="置信度门控：4路推理读不确定性，低置信区不强猜（见 E017/E018，约 4 倍耗时）。"
                         "--no-gate 可在 --preset best 下单独关闭它")
    ap.add_argument("--ab-gain", type=float, default=None,
                    help="ab 色度增益（默认 1.0；--ckpt paper 时默认 5.0。paper 输出幅度仅 1/10，"
                         "不放大等于没上色，见 E021）")
    ap.add_argument("--dark-boost", type=float, default=None, metavar="K",
                    help="暗部补色：按 L 递减放大色度，最大 K 倍（保色相，只作用于暗部）。"
                         "0=关闭。大片深色衣物（长衫/制服）建议 2.0~2.5，见 E023/E024")
    ap.add_argument("--neutral-high", action=BooleanOptionalAction, default=None,
                    help="高光中性化：把高光区的色度压到 35%%，纠正白墙/天空被上成黄色"
                         "导致的整体偏色，见 E024。--no-neutral-high 可单独关闭")
    ap.add_argument("--face-blend", type=float, default=None, metavar="A",
                    help="修复结果与原图的混合比例 A（1.0=纯 GFPGAN，默认）。"
                         "仅 --stage all / faces 生效。"
                         "0.8~0.9 可保留部分原始颗粒、缓解低清照片的蜡像感，见 E038")
    ap.add_argument("--face-parse", action=BooleanOptionalAction, default=None,
                    help="人脸解析语义约束：把皮肤色相旋向 52°、唇旋向 18°（只改色相，"
                         "不动彩度与 L）。用于纠正整张脸发黄，见 E036。--no-face-parse 可单独关闭")
    ap.add_argument("--face-parse-mix", type=float, default=1.0, metavar="M",
                    help="解析约束强度 0~1（默认 1.0）。0.6 适合希望保留原色调的场合")
    ap.add_argument("--preset", default="best", choices=["none", "best"],
                    help="预设档。best（**默认**）= modelscope + 门控 + 暗补1.4 + 高光中性 "
                         "+ 人脸语义 + 皮肤彩度补偿 + 修复混合 0.85（E048/E049 三张真黑白"
                         "老照片实测最优）。none = 回到出厂裸跑（不挂任何后处理），"
                         "用于需要与历史结果严格对齐或做对照实验。代价：best 的门控是"
                         "4 路推理，但实测只慢 8%%")
    ap.add_argument("--skin-c", type=float, default=None, metavar="K",
                    help="皮肤/唇彩度补偿上限倍数（默认 1.0=不补偿）。只在 --gate 下有意义："
                         "以门控前那一路推理的 ab 为基准，把被门控收缩掉的彩度还回来，"
                         "最多补 K 倍。基准存在意味着门控没压过的皮肤完全不动，"
                         "因此不会过冲（E049c 实测三张图皮肤 C* 全部回到出厂水平）。色相不变")
    args = ap.parse_args()

    # 预设档展开：三态语义 —— None=用户未指定（用预设值），
    # True/具体数值=用户显式开启（优先），False/0=用户显式关闭（**必须能关掉**）。
    # E050 修复：原先用 `action="store_true"` + "数值等于默认值"判断，导致
    # --preset best 下无法单独关闭任一开关（--no-gate 无效、写 --dark-boost 0 被改回 1.4）。
    _p = args.preset
    if _p == "best":
        args.gate = True if args.gate is None else args.gate
        args.neutral_high = True if args.neutral_high is None else args.neutral_high
        args.face_parse = True if args.face_parse is None else args.face_parse
        args.dark_boost = 1.4 if args.dark_boost is None else args.dark_boost
        args.face_blend = 0.85 if args.face_blend is None else args.face_blend
        args.skin_c = 1.8 if args.skin_c is None else args.skin_c
    else:  # none
        args.gate = False if args.gate is None else args.gate
        args.neutral_high = False if args.neutral_high is None else args.neutral_high
        args.face_parse = False if args.face_parse is None else args.face_parse
        args.dark_boost = 0.0 if args.dark_boost is None else args.dark_boost
        args.face_blend = 1.0 if args.face_blend is None else args.face_blend
        args.skin_c = 1.0 if args.skin_c is None else args.skin_c

    # --ab-gain 另有含义：None 时按权重决定（paper 需要 5.0，见 E021）
    if args.ab_gain is None:
        args.ab_gain = 5.0 if args.ckpt == "paper" else 1.0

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
        stage_faces(paths, blend=args.face_blend)
    elif args.stage == "color":
        stage_color(paths, args.input_size, args.force, args.saturation, args.prep,
                    args.ckpt, args.gate, args.ab_gain, args.dark_boost, args.neutral_high,
                    args.face_parse, args.face_parse_mix, args.skin_c)
    else:  # all: 阶段隔离
        self_run("faces", paths, args.input_size, args.force, args.saturation, args.prep,
                 args.ckpt, args.gate, args.ab_gain, args.dark_boost, args.neutral_high,
                 args.face_blend, args.face_parse, args.face_parse_mix, args.skin_c,
                 args.preset)
        # 修复产物进入上色段
        color_inputs = []
        for p in paths:
            r = p.with_name(p.stem + "_restored.jpg")
            color_inputs.append(r if r.exists() else p)
        self_run("color", color_inputs, args.input_size, args.force,
                 args.saturation, args.prep, args.ckpt, args.gate, args.ab_gain,
                 args.dark_boost, args.neutral_high, args.face_blend,
                 args.face_parse, args.face_parse_mix, args.skin_c, args.preset)


if __name__ == "__main__":
    main()
