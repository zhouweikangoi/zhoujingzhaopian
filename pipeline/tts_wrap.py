#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
TTS 封装（句子切分 → 分句合成 → ffmpeg 拼接）

后端（backend="auto" 时依序尝试）：
- sapi       ：Windows 自带中文语音（离线零依赖；本机已探测到 Microsoft Huihui zh-CN）
- edge       ：edge-tts 在线神经语音（zh-CN-XiaoxiaoNeural，需网络，质量更好）
- cosyvoice2 ：预留接口——表演者录音就位后在 .venv-voice 中接入
               （docs/声源方案-表演型拟真.md）

一切合成音频均为 AI 合成语音，界面必须常驻标识（见 app_chat.py）。
用法：python pipeline/tts_wrap.py "句子一。句子二！" output/tts_test.wav
"""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
try:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:  # noqa: BLE001 —— 兜底到 PATH 里的 ffmpeg
    FFMPEG = "ffmpeg"

_SENT_SPLIT = re.compile(r"(?<=[。！？；!?;])|\n+")


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENT_SPLIT.split(text) if p and p.strip()]
    out = []
    for p in parts:  # 超长句按逗号二次切（长句拖沓，也便于"先合成先播"）
        while len(p) > 60:
            cut = p.rfind("，", 0, 60)
            cut = cut if cut > 20 else 60
            out.append(p[:cut].rstrip("，"))
            p = p[cut:].lstrip("，")
        if p:
            out.append(p)
    return out or ([text.strip()] if text.strip() else [])


def _sapi(sentences: list[str], tmpdir: Path) -> list[Path]:
    """Windows SAPI：生成 ps1 脚本，逐句输出 wav（离线，本机中文语音）"""
    data_file = tmpdir / "sents.json"
    data_file.write_text(json.dumps(sentences, ensure_ascii=False), encoding="utf-8")
    ps = tmpdir / "tts.ps1"
    ps.write_text(
        "$ErrorActionPreference = 'Stop'\n"
        "Add-Type -AssemblyName System.Speech\n"
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer\n"
        "$v = $s.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Culture.Name -like 'zh*' } | Select-Object -First 1\n"
        "if ($v) { $s.SelectVoice($v.VoiceInfo.Name) }\n"
        "$s.Rate = 0; $s.Volume = 100\n"
        "$sents = @([System.IO.File]::ReadAllText($args[0], [System.Text.Encoding]::UTF8) | ConvertFrom-Json)\n"
        "for ($i = 0; $i -lt $sents.Count; $i++) {\n"
        "  $out = Join-Path $args[1] ('s{0:d3}.wav' -f $i)\n"
        "  $s.SetOutputToWaveFile($out)\n"
        "  $s.Speak($sents[$i])\n"
        "  $s.SetOutputToNull()\n"
        "}\n",
        encoding="utf-8",
    )
    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
                    "-File", str(ps), str(data_file), str(tmpdir)], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return sorted(tmpdir.glob("s*.wav"))


def _edge(sentences: list[str], tmpdir: Path) -> list[Path]:
    import asyncio
    import edge_tts

    async def run():
        for i, s in enumerate(sentences):
            await edge_tts.Communicate(s, "zh-CN-XiaoxiaoNeural").save(str(tmpdir / f"s{i:03d}.mp3"))

    asyncio.run(run())
    return sorted(tmpdir.glob("s*.mp3"))


def _cosyvoice2(text: str, tmpdir: Path) -> list[Path]:
    """跨 venv 子进程调用 CosyVoice2（.venv-voice），零样本克隆当前参考音色"""
    ref = PROJECT / "assets" / "voice" / "ref_tmp.wav"  # 表演者录音就位后替换此文件
    ref_text = ("大家好，这里是走进一张照片交互系统的语音合成测试，"
                "今天我们验证零样本克隆链路是否可以正常工作。")  # 须与 ref 音频逐字一致
    if not ref.exists():
        raise RuntimeError("缺少参考音频 assets/voice/ref_tmp.wav")
    out = tmpdir / "cosyvoice_full.wav"
    subprocess.run([str(PROJECT / ".venv-voice" / "Scripts" / "python.exe"),
                    str(PROJECT / "pipeline" / "voice_cosyvoice.py"),
                    "--text", text, "--out", str(out),
                    "--ref", str(ref), "--ref-text", ref_text],
                   check=True, cwd=str(PROJECT),
                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if not out.exists() or out.stat().st_size < 1000:
        raise RuntimeError("CosyVoice2 输出异常")
    return [out]


def _concat(files: list[Path], out_wav: Path) -> None:
    lst = out_wav.parent / (out_wav.stem + "_list.txt")
    lst.write_text("".join(f"file '{f.as_posix()}'\n" for f in files), encoding="utf-8")
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                    "-i", str(lst), "-ar", "24000", "-ac", "1", str(out_wav)], check=True)
    lst.unlink()


def synthesize(text: str, out_path: str | Path, backend: str = "auto") -> tuple[Path, str]:
    """文本 → 分句合成 → 拼接 wav；返回 (输出路径, 实际后端)"""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sents = split_sentences(text)
    if not sents:
        raise ValueError("空文本")
    errs = []
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        order = [backend] if backend != "auto" else ["sapi", "edge"]
        for b in order:
            try:
                if b == "sapi":
                    files = _sapi(sents, td)
                elif b == "edge":
                    files = _edge(sents, td)
                elif b == "cosyvoice2":
                    # 主后端：零样本克隆当前参考音色；注意跨 venv 子进程含模型冷加载（约 1 分钟）
                    files = _cosyvoice2(text, td)
                else:
                    raise ValueError(f"未知后端 {b}")
                _concat(files, out)
                return out, b
            except NotImplementedError:
                raise
            except Exception as e:  # noqa: BLE001 —— 尝试下一个后端
                errs.append(f"{b}: {e}")
    raise RuntimeError("全部 TTS 后端失败：" + "；".join(errs))


if __name__ == "__main__":
    text = sys.argv[1] if len(sys.argv) > 1 else "你好。这是语音链路测试。"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else PROJECT / "output" / "tts_test.wav"
    p, b = synthesize(text, out)
    print(f"TTS OK [{b}] -> {p}")
