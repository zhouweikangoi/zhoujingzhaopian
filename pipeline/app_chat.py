#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
展陈交互界面（Gradio）· 《走进一张照片》

链路：文字提问 → 史料检索 → LLM（API/离线双模，拒答边界+出处）→ TTS 合成语音
合规：常驻"AI 生成内容"标识；每条回答附出处；语音为合成音
用法：
    python pipeline/app_chat.py                 # 网页界面 http://127.0.0.1:7860
    python pipeline/app_chat.py --cli "问题"    # 命令行冒烟测试（不起界面）
"""
import argparse
import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "pipeline"))
# 离线缓存环境变量置于一切第三方导入之前（gradio 会先拉起 huggingface_hub，
# 若晚于其导入再设置会被忽略，导致 bge 加载尝试联网）
for _k, _v in (("HF_HOME", str(PROJECT / "models" / "hf")),
               ("HF_HUB_OFFLINE", "1"), ("TRANSFORMERS_OFFLINE", "1"),
               ("TOKENIZERS_PARALLELISM", "false")):
    os.environ.setdefault(_k, _v)

AI_BANNER = (
    "⚠️ **AI 生成内容**：文字回答由模型依据史料库生成，语音为合成音，可能出错；"
    "一切以展陈史料为准。"
)


def ask(question: str) -> tuple[str, str, str, str | None]:
    """问题 → (回答文本含出处, 出处, 模式, 语音文件路径|None)"""
    import llm_client
    import tts_wrap
    from rag_store import RagStore

    hits = RagStore().search(question, k=3)
    text, src, mode = llm_client.answer(question, hits)
    try:
        wav, backend = tts_wrap.synthesize(text, PROJECT / "output" / "voice_reply.wav")
        audio = str(wav)
        print(f"[tts] {backend} -> {wav}")
    except Exception as e:  # noqa: BLE001 —— 语音失败不阻断文字回答
        print(f"[tts] 失败：{e}", file=sys.stderr)
        audio = None
    return text, src, mode, audio


def cli(question: str) -> None:
    text, src, mode, audio = ask(question)
    print(f"[模式] {mode}\n[出处] {src}\n\n{text}\n\n[语音] {audio}")


def ui() -> None:
    import gradio as gr
    from rag_store import RagStore

    store = RagStore()

    def on_submit(question: str, hist: list):
        text, src, mode, audio = ask(question)
        reply = f"{text}\n\n---\n*模式：{mode} ｜ 出处：{src}*"
        hist = hist + [
            {"role": "user", "content": question},
            {"role": "assistant", "content": reply},
        ]
        return hist, hist, audio, ""

    with gr.Blocks(title="走进一张照片 · 展陈交互（测试模式）") as demo:
        gr.Markdown(f"## 《走进一张照片》· 展陈交互（测试模式）\n\n{AI_BANNER}")
        chat = gr.Chatbot(label="对话", height=380)  # gradio 6.x：仅 messages 格式，无需 type 参数
        q = gr.Textbox(label="你的问题（文字）", placeholder="例如：红军哪一年到达陕北？")
        with gr.Row():
            btn = gr.Button("提问", variant="primary")
            clr = gr.Button("清空")
        audio = gr.Audio(label="语音回答（AI 合成音）", autoplay=True, type="filepath")
        state = gr.State([])
        btn.click(on_submit, [q, state], [chat, state, audio, q])
        clr.click(lambda: ([], [], None, ""), None, [chat, state, audio, q])
    demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", metavar="问题", help="命令行冒烟测试，不起界面")
    args = ap.parse_args()
    if args.cli:
        cli(args.cli)
    else:
        ui()
