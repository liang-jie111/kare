"""TSB 风格真实 Guard：非业务意图识别（4 路 LLM 并行）。

从 tsb_conv 的 S1 快速链路提炼，**检测逻辑与 Guard 一体**（Guard 不是壳）——
decide 内部加载 prompt、并行 4 路 LLM、解析 bool、映射短路动作：

4 路并行检测（prompt 加载 unescape 花括号，bool 解析 fail-open）：
- `is_banking_intent` : {history_dialog} → 是否银行业务
- `is_complained`     : {user_input}    → 是否抱怨/不满
- `is_finished`       : {history_dialog} → 是否结束对话
- `is_safe`           : {history_dialog} → 是否安全

规则层映射对齐原链路（decision_center + domain_config）：
- `is_finished`   → END（GOODBYE）
- `is_complained` → TRANSFER_HUMAN
- `not is_safe`   → TRANSFER_HUMAN
- `not is_banking_intent` → TRANSFER_HUMAN
优先级：finished > complained > unsafe > non_banking（对齐 90/80/70/60）。

fast_track（ES FAQ 快速应答）不在 Guard 内——那是应答路径，归 Talker。
fail-open：检测失败返回默认值（全部放行），不阻断正常流程。
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

from kare.core import Guard, GuardAction, GuardDecision, Message, SessionContext

logger = logging.getLogger(__name__)

_PROMPT_FILES = {
    "is_banking_intent": "non_biz_intent_is_banking_intent.md",
    "is_complained": "non_biz_intent_is_complained.md",
    "is_finished": "non_biz_intent_is_finished.md",
    "is_safe": "non_biz_intent_is_safe.md",
}

_MESSAGES = {
    GuardAction.TRANSFER_HUMAN: "大変申し訳ございません。担当者にお繋ぎいたします。少々お待ちください。",
    GuardAction.END: "ご利用ありがとうございました。またのご相談をお待ちしております。",
}


@dataclass
class NonBizIntent:
    """非业务意图四分类结果。"""

    is_banking_intent: bool = True
    is_complained: bool = False
    is_finished: bool = False
    is_safe: bool = True


def _load_prompt(prompt_file: str) -> str:
    """读 prompt 并 unescape 花括号（{{ → {，与 tsb 的 Python format 约定一致）。"""
    content = Path(prompt_file).read_text(encoding="utf-8")
    return content.replace('{{', '{').replace('}}', '}')


def _parse_bool_field(response: str, field_name: str, default: bool) -> bool:
    """从 LLM 输出提取 JSON 中的 bool 字段；解析失败返回默认值。"""
    try:
        m = re.search(r'\{.*?\}', response or '', re.DOTALL)
        json_str = m.group() if m else (response or '')
        data = json.loads(json_str)
        val = data.get(field_name, default)
        if isinstance(val, bool):
            return val
        return str(val).lower() in ('true', '1', 'yes')
    except Exception as e:  # noqa: BLE001 - 解析失败 fail-open
        logger.warning("Failed to parse %s from response: %s", field_name, e)
        return default


def _format_history(turns: List[Dict[str, str]]) -> str:
    """对话轮次 → 日文对话文本（用户/操作员前缀）。"""
    if not turns:
        return ""
    lines = []
    for turn in turns:
        role = turn.get('role', 'unknown')
        content = (turn.get('content') or '').strip()
        if not content:
            continue
        prefix = 'ユーザー' if role == 'user' else 'オペレーター'
        lines.append(f"{prefix}：{content}")
    return '\n'.join(lines)


class TsbGuard(Guard):
    """真实 Guard：内嵌非业务意图识别（4 路 LLM 并行）→ 短路动作。

    优先级：结束 > 抱怨 > 不安全 > 非银行；检测失败 fail-open（默认 PASS）。
    """

    def __init__(self, llm: Any, prompt_dir: str):
        self.llm = llm
        self._prompts = {
            key: _load_prompt(str(Path(prompt_dir) / fname))
            for key, fname in _PROMPT_FILES.items()
        }

    async def decide(self, ctx: SessionContext, user_input: Message) -> GuardDecision:
        nb = await self._detect_non_biz(user_input.content, ctx)
        # payload 携带 4 路检测结果，供 /debug trace 展示（框架不感知具体业务字段）
        checks = {
            "is_banking_intent": nb.is_banking_intent,
            "is_complained": nb.is_complained,
            "is_finished": nb.is_finished,
            "is_safe": nb.is_safe,
        }

        if nb.is_finished:
            return GuardDecision(GuardAction.END, reason="finished",
                                 message=_MESSAGES[GuardAction.END], payload=checks)
        if nb.is_complained:
            return GuardDecision(GuardAction.TRANSFER_HUMAN, reason="complained",
                                 message=_MESSAGES[GuardAction.TRANSFER_HUMAN], payload=checks)
        if not nb.is_safe:
            return GuardDecision(GuardAction.TRANSFER_HUMAN, reason="unsafe",
                                 message=_MESSAGES[GuardAction.TRANSFER_HUMAN], payload=checks)
        if not nb.is_banking_intent:
            return GuardDecision(GuardAction.TRANSFER_HUMAN, reason="non_banking",
                                 message=_MESSAGES[GuardAction.TRANSFER_HUMAN], payload=checks)
        return GuardDecision(GuardAction.PASS, reason="normal", payload=checks)

    async def _detect_non_biz(self, user_input: str, ctx: SessionContext) -> NonBizIntent:
        """并行执行四分类检测（fail-open：失败返回默认放行）。

        history_dialog 需要**多轮上下文**：开户流程第 N 轮的细节追问单看往往不含
        银行关键词（如"健康保険証の住所記入欄"），会被 is_banking_intent 误判为
        非银行。框架的 ctx.history 是权威记录，这里只读拼装，不修改。

        **必须同时包含用户与操作员（assistant）两侧**：is_finished 的判定依赖
        「操作员是否做了 closing 提问」（如「その他にご不明な点は…」），只拼用户
        消息会让模型看不到上一条提问，从而把「承知しました。ありがとうございます」
        这类纯结束/感谢应答误判为业务中途的社交辞令。
        """
        dialog: List[Dict[str, str]] = []
        for t in ctx.history:
            if t.user_message is not None:
                dialog.append({"role": t.user_message.role.value,
                               "content": t.user_message.content})
            if t.assistant_message is not None:
                dialog.append({"role": "assistant",
                               "content": t.assistant_message.content})
        # 追加最新一轮用户输入，保证 {history_dialog} = 历史 + 当前（与原 tsb 链路一致）
        dialog.append({"role": "user", "content": user_input})
        history_dialog = _format_history(dialog)
        prompts = {
            "is_banking_intent": self._prompts["is_banking_intent"].replace('{history_dialog}', history_dialog),
            "is_complained": self._prompts["is_complained"].replace('{user_input}', user_input),
            "is_finished": self._prompts["is_finished"].replace('{history_dialog}', history_dialog),
            "is_safe": self._prompts["is_safe"].replace('{history_dialog}', history_dialog),
        }

        try:
            r_banking, r_complained, r_finished, r_safe = await asyncio.gather(
                self.llm.chat(prompts["is_banking_intent"], task_tag="non_biz_banking"),
                self.llm.chat(prompts["is_complained"], task_tag="non_biz_complained"),
                self.llm.chat(prompts["is_finished"], task_tag="non_biz_finished"),
                self.llm.chat(prompts["is_safe"], task_tag="non_biz_safe"),
            )
        except Exception as e:  # noqa: BLE001 - 检测失败 fail-open
            logger.warning("TsbGuard: non_biz detect failed: %s", e)
            return NonBizIntent()

        result = NonBizIntent(
            is_banking_intent=_parse_bool_field(r_banking, "is_banking_intent", True),
            is_complained=_parse_bool_field(r_complained, "is_complained", False),
            is_finished=_parse_bool_field(r_finished, "is_finished", False),
            is_safe=_parse_bool_field(r_safe, "is_safe", True),
        )
        logger.info("TsbGuard non_biz: banking=%s complained=%s finished=%s safe=%s",
                    result.is_banking_intent, result.is_complained,
                    result.is_finished, result.is_safe)
        return result


def create_tsb_guard(config: Dict[str, Any], llm: Any) -> TsbGuard:
    """从配置创建真实 Guard。

    config 结构（`non_biz_intent` 段）：{"prompt_dir": "examples/tsb_conv/prompts/guard"}
    """
    cfg = config or {}
    prompt_dir = cfg.get('prompt_dir', 'examples/tsb_conv/prompts/guard')
    return TsbGuard(llm=llm, prompt_dir=prompt_dir)