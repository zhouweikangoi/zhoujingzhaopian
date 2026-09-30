#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
CosyVoice2 合成后端（在 .venv-voice 中运行；主环境 tts_wrap 通过子进程调用）

零样本模式：参考音频（5–10s）+ 参考文本 → 任意台词以参考音色输出。
当前参考音频为临时测试音（SAPI/edge 生成，仅验证链路）；表演者录音就位后
只替换 ref 音频与文本，本模块接口不变（docs/声源方案-表演型拟真.md）。

用法（注意用 .venv-voice 的 python）：
    .venv-voice/Scripts/python.exe pipeline/voice_cosyvoice.py \
        --text "台词一。台词二。" --out output/voice_reply.wav \
        --ref assets/voice/ref_tmp.wav --ref-text "参考音频的原文"
"""
import argparse
import os
import re
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
CV = PROJECT / "third_party" / "CosyVoice"
for _p in (str(CV), str(CV / "third_party" / "Matcha-TTS"),
           str(CV / "third_party" / "Matcha-TTS" / "matcha")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# 离线开关先于第三方库导入
os.environ.setdefault("HF_HOME", str(PROJECT / "models" / "hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# torch 2.6+ 默认 weights_only=True，老式 ckpt（如 hift/llm）会加载失败；
# 如遇加载错误可用环境变量强制旧行为（仅在信任本地权重时使用）
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import torch

_SENT = re.compile(r"(?<=[。！？；!?;])|\n+")


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENT.split(text) if p and p.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True, help="要合成的台词全文")
    ap.add_argument("--out", required=True, help="输出 wav 路径")
    ap.add_argument("--ref", required=True, help="参考音频 wav（5–10 秒）")
    ap.add_argument("--ref-text", required=True, help="参考音频原文（需逐字一致）")
    a = ap.parse_args()

    from cosyvoice.cli.cosyvoice import CosyVoice2

    model_dir = CV / "pretrained_models" / "CosyVoice2-0.5B"
    print(f"[cosyvoice2] 加载模型（fp16/CUDA={torch.cuda.is_available()}）…", flush=True)
    model = CosyVoice2(str(model_dir), load_jit=False, load_trt=False, fp16=True)

    # 直接传参考音频路径：内部每处 load_wav 都走补丁后的 soundfile 实现，
    # 按各自目标采样率正确重采样，避免张量输入的采样率歧义
    chunks = []
    for sent in split_sentences(a.text):
        for out in model.inference_zero_shot(sent, a.ref_text, str(a.ref), stream=False):
            chunks.append(out["tts_speech"])
    if not chunks:
        raise RuntimeError("合成结果为空")
    speech = torch.cat(chunks, dim=1)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # torchaudio 2.11 的 save 同样依赖 TorchCodec，改用 soundfile 直写
    import soundfile as sf
    sf.write(str(out), speech.squeeze(0).to(torch.float32).numpy(), 24000, subtype="PCM_16")
    print(f"[cosyvoice2] 完成 -> {out}（时长 {speech.shape[1] / 24000:.1f}s）")


if __name__ == "__main__":
    main()
