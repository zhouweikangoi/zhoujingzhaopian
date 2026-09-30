#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
CosyVoice 兼容补丁（幂等）

torchaudio 2.11 起 load/save 依赖 TorchCodec（Windows 无现成轮子），
而 CosyVoice 的 load_wav 用 torchaudio.load 读参考音频。
本补丁将其改为 soundfile 直读（等价实现，仅本地库依赖）。

用法：装完 CosyVoice 依赖后执行一次（setup_env.sh 第 8 步已自动调用）
    .venv-voice/Scripts/python.exe pipeline/patch_cosyvoice.py
"""
import re
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
TARGET = PROJECT / "third_party" / "CosyVoice" / "cosyvoice" / "utils" / "file_utils.py"
MARK = "# [patched] torchaudio 2.11+ 需要 TorchCodec，改用 soundfile 直读"

NEW_FN = '''def load_wav(wav, target_sr, min_sr=16000):
    """[patched] torchaudio 2.11+ 需要 TorchCodec；改用 soundfile 直读。
    支持两种输入：路径（读文件并重采样到 target_sr）；
    张量（按 min_sr->target_sr 重采样，对应 CosyVoice 内部调用约定）。"""
    import soundfile as sf
    if isinstance(wav, torch.Tensor):
        speech = wav.detach().to(torch.float32)
        sample_rate = min_sr
    else:
        speech, sample_rate = sf.read(wav, dtype="float32", always_2d=True)  # (T, ch)
        speech = torch.from_numpy(speech).transpose(0, 1)  # (ch, T)
    if speech.shape[0] > 1:
        speech = speech.mean(dim=0, keepdim=True)  # 多声道 -> 单声道
    if sample_rate != target_sr:
        assert sample_rate >= min_sr, 'wav sample rate {} must be greater than {}'.format(sample_rate, target_sr)
        speech = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=target_sr)(speech)
    return speech
'''


def main() -> None:
    if not TARGET.exists():
        sys.exit(f"未找到 {TARGET}，请先克隆 third_party/CosyVoice")

    src = TARGET.read_text(encoding="utf-8")
    if MARK in src:
        print("已打过补丁，跳过")
        return

    pattern = re.compile(
        r"def load_wav\([^)]*\):\n(?:.*?\n)*?(?=\n\n(?:def|class) |\Z)", re.M)
    m = pattern.search(src)
    if not m:
        sys.exit("补丁失败：未定位到 load_wav，请人工检查")

    src = src[:m.start()] + NEW_FN + src[m.end():]
    TARGET.write_text(src, encoding="utf-8")
    print(f"补丁完成：{TARGET}")


if __name__ == "__main__":
    main()
