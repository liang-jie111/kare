"""话术语言选择工具：按用户话语是否含日文假名，选择模板语言。

静态兜底模板无法"跟随任意语言"，这里用语言检测做双语选择：
含平假名/片假名 → 日语模板；否则中文模板（默认）。LLM 路径的
语言跟随由 prompts.py / responder.py 的【输出语言】指令承担。
"""
from __future__ import annotations


def is_japanese(text: str | None) -> bool:
    """是否含日文假名（平假名 \u3040-\u309f、片假名 \u30a0-\u30ff）。"""
    if not text:
        return False
    return any('\u3040' <= ch <= '\u30ff' for ch in text)


# ── 追问（followup）兜底 ──
FOLLOWUP_ZH = "能再具体说一下您指的是哪一项吗？"
FOLLOWUP_JA = "もう少し具体的に教えていただけますか？"


def followup_fallback(utterance: str | None) -> str:
    return FOLLOWUP_JA if is_japanese(utterance) else FOLLOWUP_ZH


# ── 反问（confirm）兜底 ──
CONFIRM_ZH = "我理解您是想要这个操作，确认一下对吗？"
CONFIRM_JA = "お客様のお考えはこの操作でよろしいでしょうか。ご確認させてください。"


def confirm_fallback(utterance: str | None) -> str:
    return CONFIRM_JA if is_japanese(utterance) else CONFIRM_ZH


# ── 混合（mixed）兜底 ──
MIXED_ZH = "先跟您确认一下，是这个意思吗？\n另外，还需要您补充一下具体细节。"
MIXED_JA = ("まずご確認させてください。この内容でよろしいでしょうか。\n"
            "あわせて、具体的な内容も教えていただけますか？")


def mixed_fallback(utterance: str | None) -> str:
    return MIXED_JA if is_japanese(utterance) else MIXED_ZH