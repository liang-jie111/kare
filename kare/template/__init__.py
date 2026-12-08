"""kare.template: 可复用的参考实现（模板组件）。

与 kare.tool（纯基础设施）区分：这里是**开箱即用的组件模板**——
拿去做参考/改造成自己的业务组件，而非直接依赖的工具。

- `RagTalker`：极简 RAG 应答器（检索 → 拼知识 → LLM 生成），
  实现 Talker 协议，注入 llm + retriever 即可用。
- `clarify.ClarifyGuard`：clarify_agent 澄清决策引擎的 Guard 层嵌入模板
  （追问/反问/混合 → CLARIFY 短路；可选依赖，fail-open 降级）。
"""

from kare.template.rag_talker import RagTalker

try:  # pragma: no cover - 可选依赖：clarify_agent 不可用不影响 kare 本体
    from kare.template.clarify import (
        ChainedGuard,
        ClarifyGuard,
        ParallelGuard,
        create_clarify_guard,
    )
except ImportError:  # pragma: no cover
    ChainedGuard = None           # type: ignore[assignment]
    ClarifyGuard = None           # type: ignore[assignment]
    ParallelGuard = None          # type: ignore[assignment]
    create_clarify_guard = None   # type: ignore[assignment]

__all__ = ["RagTalker", "ChainedGuard", "ClarifyGuard", "ParallelGuard",
           "create_clarify_guard"]