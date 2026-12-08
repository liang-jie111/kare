"""RagTalker：极简 RAG 应答器（从 tsb_conv 的 RAG 链路提炼）。

tsb_conv 的 RAG 链路（rag_service + rag_generator + es + embedding）包含三路召回
融合、主题判别控制标签、logprobs 收集、halu/relevance 阻断、fail_open 策略等约
2000 行逻辑。本类只保留核心骨架：

    原始 query → 检索 top-k → 拼知识 → LLM 生成 → 应答

只依赖两个可注入件（kare 风格，鸭子类型）：
- `llm`：kare.tool.LLMClient（或任意 `.chat(prompt, system_instruction, task_tag)`）
- `retriever`：任意 `.retrieve(query, top_k)` → list[dict]（如 ES/向量库封装，
  每条含 question / answer / score）

质量策略（halu / relevance / 知识不足时的措辞）**不内嵌**——本类只报告
`quality_ok` 与 docs 元信息，由业务在 Guard / 策略层编排诚实出口。
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional

from kare.core import Message, Role, SessionContext, Talker, TalkerResult

logger = logging.getLogger(__name__)

# 默认生成 prompt（业务可传 prompt_template 覆盖；占位符：user_input / candidate_kg / prev_summary）
_DEFAULT_PROMPT = """你是专业客服助理。请严格依据「检索到的候选知识」回答用户问题。

# 响应要求
1. 严格仅依据候选知识回答，禁止使用模型自身知识，禁止添加知识外的细节/条件/数字/规则。
2. 使用亲切、自然、礼貌、口语化的表达，简洁清晰，适合朗读。
3. **若候选知识为空或不足以回答**：优先基于对话上下文（上一轮摘要）回应；
   上下文也不足时，礼貌询问用户更多信息以澄清需求，而不是拒绝回答或编造。
4. 只输出回复正文，禁止 Markdown/列表/额外说明。

# 候选知识（JSON 数组，每条含 question/answer/score）
{candidate_kg}

## 上一轮对话摘要（为空或首轮时忽略）
{prev_summary}

## 用户问题
{user_input}
"""


def _format_history(history: Any, window: int) -> str:
    """把 ctx.history（Turn 列表）格式化为「用户/助手」交替文本。

    只取最近 `window` 轮（window <= 0 表示不截断）。框架层不依赖业务格式化函数，
    也不绑定业务称谓，保持通用。
    """
    turns = list(history or [])
    if window and window > 0:
        turns = turns[-window:]
    lines = []
    for t in turns:
        user_msg = getattr(t, "user_message", None)
        assistant_msg = getattr(t, "assistant_message", None)
        if user_msg is not None and user_msg.content:
            lines.append(f"用户：{user_msg.content}")
        if assistant_msg is not None and assistant_msg.content:
            lines.append(f"助手：{assistant_msg.content}")
    return "\n".join(lines)


def _parse_rewritten_query(raw: Any) -> str:
    """从改写 LLM 输出中取 `{"query": "..."}`；解析失败时退回单行文本。

    返回空串表示无法可靠解析，调用方回退原 query（fail-open）。
    """
    text = (raw or "").strip()
    if not text:
        return ""

    # 1) 优先解析 JSON（允许被 ``` 围栏或少量说明包裹）
    m = re.search(r'\{.*?\}', text, re.DOTALL)
    if m:
        try:
            data = json.loads(m.group())
            q = data.get("query") if isinstance(data, dict) else None
            if isinstance(q, str) and q.strip():
                return q.strip()
        except (ValueError, TypeError):
            pass

    # 2) 退路：纯文本输出取第一行，去掉围栏/引号/「改写后…：」前缀
    line = text.splitlines()[0].strip()
    line = re.sub(r'^```(?:json)?\s*', '', line).strip('`').strip()
    line = re.sub(r'^(改写(后)?(的)?(问题|问句|查询|query)\s*[:：])\s*', '', line, flags=re.IGNORECASE)
    line = line.strip('"\'“”「」')
    return line.strip()


class RagTalker(Talker):
    """极简 RAG 应答器：检索 top-k 知识 → 带知识生成答案。

    - 检索不到文档也**生成对话**：prompt 引导 LLM 用上下文（prev_summary）回应，
      或礼貌追问更多信息以澄清需求
    - 只负责「检索 + 生成」；质量信号 = 有知识且生成成功（quality_ok），
      判定交给业务策略层（meta.docs 供参考）
    """

    def __init__(
        self,
        llm: Any,
        retriever: Any,
        *,
        system_instruction: Optional[str] = None,
        prompt_template: Optional[str] = None,
        top_k: int = 5,
        doc_max: int = 5,
        content_max_len: int = 800,
        history_window: int = 0,
        query_rewrite_prompt: Optional[str] = None,
        query_rewrite_history_window: int = 0,
    ):
        self._llm = llm
        self.retriever = retriever
        self._system_instruction = system_instruction
        self._prompt = prompt_template or _DEFAULT_PROMPT
        self._top_k = top_k
        self._doc_max = doc_max
        self._content_max_len = content_max_len
        self._history_window = history_window
        # 检索前 query 改写：prompt 由业务注入（占位符 history_dialog / user_input），
        # 缺省 None = 不改写，检索直接用原 query。
        self._query_rewrite_prompt = query_rewrite_prompt
        self._query_rewrite_history_window = query_rewrite_history_window

    async def respond(self, ctx: SessionContext, user_input: Message) -> TalkerResult:
        query = user_input.content

        # 0. 检索前改写：结合对话历史消解指代/省略，使其可独立理解。
        #    未配置 / 首轮无历史 / 改写失败 → 回退原 query（不阻断检索）。
        search_query = await self._rewrite_query(ctx, query)

        # 1. 检索 top-k 知识（失败不致命 → 走知识不足出口）
        try:
            docs = list(await self.retriever.retrieve(search_query, top_k=self._top_k) or [])
        except Exception as e:  # noqa: BLE001 - 检索失败不致命
            logger.warning("RagTalker: retrieve failed: %s", e)
            docs = []
        docs = docs[: self._doc_max]

        # 3. 拼知识 + 生成 prompt（prev_summary 取 ctx.gist，上一轮摘要）。
        #    检索不到文档也生成对话：prompt 引导 LLM 用上下文回应或追问澄清。
        prompt = (
            self._prompt
            .replace("{user_input}", query or "")
            .replace("{candidate_kg}", self._format_knowledge(docs))
            .replace("{prev_summary}", ctx.gist or "")
            .replace("{history_dialog}", _format_history(ctx.history, self._history_window))
        )

        # 4. LLM 生成
        try:
            answer = await self._llm.chat(
                prompt, system_instruction=self._system_instruction, task_tag="rag"
            )
        except Exception as e:  # noqa: BLE001 - LLM 失败走不可信出口
            logger.warning("RagTalker: llm chat failed: %s", e)
            return TalkerResult(
                message=Message(role=Role.ASSISTANT, content=""),
                route="rag_talker",
                quality_ok=False,
                meta={"docs": len(docs), "error": str(e), "rewritten_query": search_query},
            )

        return TalkerResult(
            message=Message(role=Role.ASSISTANT, content=answer or ""),
            route="rag_talker",
            quality_ok=bool(answer and docs),   # 有知识且生成成功才算可信
            meta={"docs": len(docs), "rewritten_query": search_query},
        )

    async def _rewrite_query(self, ctx: SessionContext, query: str) -> str:
        """结合对话历史把当前 query 改写成可独立理解的问句（用于检索）。

        fail-open：未配置 prompt / 无历史 / LLM 异常 / 解析失败 → 原样返回。
        首轮无历史时原句已无指代可消解，直接跳过以省一次 LLM 调用。
        """
        if not self._query_rewrite_prompt or not (query or "").strip():
            return query
        history = _format_history(ctx.history, self._query_rewrite_history_window)
        if not history.strip():
            return query

        prompt = (
            self._query_rewrite_prompt
            .replace("{history_dialog}", history)
            .replace("{user_input}", query)
        )
        try:
            raw = await self._llm.chat(prompt, task_tag="query_rewrite")
        except Exception as e:  # noqa: BLE001 - 改写失败不致命
            logger.warning("RagTalker: query rewrite failed, fallback to original: %s", e)
            return query

        rewritten = _parse_rewritten_query(raw)
        if not rewritten:
            logger.warning(
                "RagTalker: query rewrite unparsable, fallback to original: %r",
                (raw or "")[:200],
            )
            return query
        logger.info("RagTalker query rewrite: %r -> %r", query, rewritten)
        return rewritten

    def _format_knowledge(self, docs: list[dict]) -> str:
        """把检索结果序列化为注入 prompt 的 JSON（只取安全字段，截断超长内容）。

        兼容两种知识 schema：question/answer（ES 问答）与 summary/content（向量知识）。
        """
        items = []
        for d in docs:
            question = (d.get("question") or d.get("summary") or "").strip()[: 200]
            answer = (d.get("answer") or d.get("content") or "").strip().replace("\n", " ")
            # content_max_len <= 0 表示不截断（完整知识入库）
            if self._content_max_len and self._content_max_len > 0:
                answer = answer[: self._content_max_len]
            items.append({
                "question": question,
                "answer": answer,
                "score": round(float(d.get("score", 0.0) or 0.0), 4),
            })
        return json.dumps(items, ensure_ascii=False)