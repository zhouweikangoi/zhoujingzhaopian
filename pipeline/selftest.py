#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
一键自检（演示/答辩前的"还活着"检查）

默认快速档（<30 秒）：
    交互链三路径（正常问答/边界拒答/史料外问题）
    + TTS（sapi 后端落盘断言）
    + 渲染模块导入检查
可选：
    --voice  额外验证 CosyVoice2 后端（跨 venv 冷加载，约 2 分钟）
    --full   额外验证视差渲染（约 1 分钟）

任一失败退出码 1；全部通过打印 PASS 汇总。
用法：python pipeline/selftest.py [--voice] [--full]
"""
import argparse
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "pipeline"))
import os  # noqa: E402 —— 离线开关必须先于 gradio/transformers 链
for _k, _v in (("HF_HOME", str(PROJECT / "models" / "hf")),
               ("HF_HUB_OFFLINE", "1"), ("TRANSFORMERS_OFFLINE", "1"),
               ("TOKENIZERS_PARALLELISM", "false"), ("TURBOPIPE", "0")):
    os.environ.setdefault(_k, _v)

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn, *a, **kw) -> None:
    try:
        info = fn(*a, **kw) or ""
        RESULTS.append((name, True, str(info)))
        print(f"  PASS  {name} {info}")
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, str(e)))
        print(f"  FAIL  {name} -> {e}")


def test_rag_normal() -> str:
    import llm_client
    from rag_store import RagStore
    hits = RagStore().search("红军哪一年到达陕北？", k=3)
    text, src, mode = llm_client.answer("红军哪一年到达陕北？", hits)
    assert hits and hits[0]["score"] > 0.3, f"检索分过低: {hits[0]['score']:.2f}"
    assert "出处" in text and mode in ("api", "offline"), f"mode={mode}"
    return f"top1={hits[0]['id']} mode={mode}"


def test_rag_refuse() -> str:
    import llm_client
    from rag_store import RagStore
    text, src, mode = llm_client.answer("评价一下领导人", RagStore().search("评价一下领导人"))
    assert mode == "refuse" and "答不准" in text
    return "拒答话术正确"


def test_rag_no_evidence() -> str:
    import llm_client
    from rag_store import RagStore
    text, src, mode = llm_client.answer("今天天气怎么样？", RagStore().search("今天天气怎么样？"))
    assert mode == "no-evidence" and "没有相关记载" in text
    return "无史料话术正确"


def test_tts_sapi() -> str:
    import tts_wrap
    out = PROJECT / "output" / "selftest_tts.wav"
    _, backend = tts_wrap.synthesize("自检语音测试，一句话。", out, backend="sapi")
    assert out.exists() and out.stat().st_size > 10000, f"wav 过小: {out.stat().st_size}"
    return f"backend={backend}"


def test_voice_cosyvoice() -> str:
    import subprocess
    out = PROJECT / "output" / "selftest_cosyvoice.wav"
    subprocess.run([str(PROJECT / ".venv-voice" / "Scripts" / "python.exe"),
                    str(PROJECT / "pipeline" / "voice_cosyvoice.py"),
                    "--text", "自检。这是 CosyVoice2 后端测试。",
                    "--out", str(out),
                    "--ref", str(PROJECT / "assets" / "voice" / "ref_tmp.wav"),
                    "--ref-text", "大家好，这里是走进一张照片交互系统的语音合成测试，"
                                  "今天我们验证零样本克隆链路是否可以正常工作。"],
                   check=True, cwd=str(PROJECT))
    assert out.exists() and out.stat().st_size > 50000
    return "wav 已落盘"


def test_render_import() -> str:
    import render_parallax  # noqa: F401 —— 导入即验证依赖链
    return "模块导入正常"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", action="store_true", help="加测 CosyVoice2（约 2 分钟）")
    ap.add_argument("--full", action="store_true", help="加测视差渲染（约 1 分钟）")
    args = ap.parse_args()

    print("== 《走进一张照片》自检 ==")
    check("RAG·正常问答", test_rag_normal)
    check("RAG·边界拒答", test_rag_refuse)
    check("RAG·史料外问题", test_rag_no_evidence)
    check("TTS·sapi 落盘", test_tts_sapi)
    check("渲染·模块导入", test_render_import)
    if args.voice:
        check("CosyVoice2·零样本", test_voice_cosyvoice)
    if args.full:
        def _render() -> str:
            import render_parallax  # noqa: F401
            import render_parallax as rp
            from PIL import Image
            img = rp.cover_resize(Image.open(PROJECT / "assets/photos/test_old_photo.jpg"), 640, 360)
            return f"测试图就绪 {img.size}"
        check("渲染·素材就绪", _render)

    fails = [r for r in RESULTS if not r[1]]
    print(f"\n== 汇总: {len(RESULTS) - len(fails)}/{len(RESULTS)} PASS ==")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
