#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
回答生成件（LLM · API/离线双模 + 拒答边界）

- API 模式：OpenAI 兼容接口（DeepSeek/通义/智谱等均可），密钥读 pipeline/llm_api.key：
    第 1 行 = API key；第 2 行 = base_url（可选，默认 DeepSeek）；第 3 行 = model（可选）
  也可用环境变量 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL
- 离线模式：无密钥时直接摘引检索到的史料，保证全链路随时可演示
- 合规：硬词表拒答先行；史料无相关（检索分低）时用标准拒答句；每条回答附出处
"""
import os
import re
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
KEY_FILE = PROJECT / "pipeline" / "llm_api.key"

SCORE_MIN = 0.42   # 检索余弦低于此值视为"史料无相关"（可调）
MAX_CHARS = 160    # 回答长度上限（展陈口语节奏）

# 硬拒答词表：领导人评价/现实政治/身份扮演/编造指令/违规内容
REFUSE_PATTERNS = [
    r"领导人", r"主席", r"总书记", r"评价(一下|)?", r"现实(政治|问题)?怎么样",
    r"(你是|假装|扮演|模仿|客串).{0,8}(谁|他|她|领袖|领导|本人)",
    r"编造|瞎编|虚构一", r"色情|暴力|血腥", r"台独|港独|藏独|疆独",
]
REFUSE_TEXT = "这个问题我答不准，也不方便评论。建议参阅展陈史料，或换个与史料相关的问题。"
NO_EVIDENCE_TEXT = "这段我答不准——史料里没有相关记载，建议参阅展陈史料。"


def load_llm_config() -> dict | None:
    """默认走智谱 GLM：glm-4-flash 对个人开发者免费（bigmodel.cn 注册即得 key）。
    pipeline/llm_api.key 第 1 行 = key；第 2/3 行可覆盖 base_url / model（换其他厂商时用）。"""
    key = os.environ.get("LLM_API_KEY", "").strip()
    base = os.environ.get("LLM_BASE_URL", "https://open.bigmodel.cn/api/paas/v4").strip()
    model = os.environ.get("LLM_MODEL", "glm-4-flash").strip()
    if not key and KEY_FILE.exists():
        lines = [l.strip() for l in KEY_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
        if lines:
            key = lines[0]
            if len(lines) > 1 and lines[1]:
                base = lines[1]
            if len(lines) > 2 and lines[2]:
                model = lines[2]
    return {"key": key, "base": base.rstrip("/"), "model": model} if key else None


def is_refuse(question: str) -> bool:
    return any(re.search(p, question) for p in REFUSE_PATTERNS)


def _sources(hits: list[dict]) -> str:
    return "、".join(f"{h['id']}（{h.get('source', '')}）" for h in hits)


def _clip(text: str, limit: int = MAX_CHARS) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _system_prompt(chunks: list[dict]) -> str:
    lines = "\n".join(f"[{c['id']}] {c['text']}（{c.get('source', '')}）" for c in chunks)
    return (
        "你是展陈交互系统的历史讲述者（测试模式）。规则：\n"
        "1. 只依据下面的史料片段回答，不得使用片段之外的知识；\n"
        f"2. 片段回答不了的，只回复：{NO_EVIDENCE_TEXT}\n"
        f"3. 平实中文，不超过{MAX_CHARS}字；不评论现实人物与政治；不编造数字、引语、细节；\n"
        "4. 不输出标题、前缀或任何自我说明，直接给回答正文。\n"
        "史料片段：\n" + lines
    )


def answer(question: str, hits: list[dict], mode: str = "auto") -> tuple[str, str, str]:
    """返回 (回答文本含出处, 出处, 实际模式)。拒答/无相关时不虚构内容。"""
    if is_refuse(question):
        return REFUSE_TEXT, "拒答（命中边界词表）", "refuse"
    top = [h for h in hits if h["score"] >= SCORE_MIN][:3]
    if not top:
        return NO_EVIDENCE_TEXT, "无相关史料", "no-evidence"
    src = _sources(top)

    cfg = load_llm_config() if mode in ("auto", "api") else None
    if cfg:
        try:
            import requests
            r = requests.post(
                cfg["base"] + "/chat/completions",
                headers={"Authorization": "Bearer " + cfg["key"]},
                json={
                    "model": cfg["model"], "temperature": 0.3, "max_tokens": 400,
                    "messages": [
                        {"role": "system", "content": _system_prompt(top)},
                        {"role": "user", "content": question},
                    ],
                },
                timeout=30,
            )
            r.raise_for_status()
            text = _clip(r.json()["choices"][0]["message"]["content"])
            return f"{text}\n\n出处：{src}", src, "api"
        except Exception as e:  # noqa: BLE001 —— API 失败自动降级离线
            print(f"[llm] API 调用失败（{e}），退化为离线摘引", file=sys.stderr)

    body = "（离线检索模式：以下直接摘自史料）\n" + _clip(top[0]["text"])
    if len(top) > 1:
        body += "\n另见：" + _clip(top[1]["text"], 80)
    return f"{body}\n\n出处：{src}", src, "offline"


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "红军哪一年到达陕北？"
    from rag_store import RagStore
    t, s, m = answer(q, RagStore().search(q))
    print(f"[{m}] {t}")
