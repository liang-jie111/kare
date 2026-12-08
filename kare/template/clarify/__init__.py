"""kare.template.clarify: clarify_agent 澄清决策引擎的 kare 嵌入模板。

把 clarify_agent 澄清决策引擎（**已随仓库 vendored**，见
`kare/template/clarify_agent/`，离线可用；外部安装的 clarify_agent 仍可
作为兜底导入源）接入 kare Guard 层的参考实现：

- `ClarifyGuard`：实现 kare Guard 协议——每轮调 clarify_agent 的澄清决策
  （追问/反问/混合/不澄清），映射为细分 GuardAction 短路 / PASS 放行：
  追问→CLARIFY_FOLLOWUP、反问→CLARIFY_CONFIRM、混合→CLARIFY_MIXED
  （route = guard_clarify_followup / guard_clarify_confirm / guard_clarify_mixed，
  reason = 针对对话内容的解释）；鸭子类型注入 engine，可选依赖、fail-open 降级。
- `ctx_to_dialog_state`：SessionContext → DialogState 数据适配器
  （history / facts / gist / triggers / last_retrieved_docs → 澄清输入）。

依赖说明：本模块**不硬依赖 clarify_agent**（kare 框架保持独立）；
engine 的 run_dialog 接口见 `kare/template/clarify/clarify_guard.py`。
推荐用 `create_clarify_guard` 工厂（懒加载 clarify_agent）。

用法:
    from kare.template.clarify import ClarifyGuard, create_clarify_guard

    # 进程内直调（引擎注入；vendored 引擎在 kare.template.clarify_agent）
    from kare.template.clarify_agent import UnifiedClarifyAgent, OpenAIClient
    guard = ClarifyGuard(UnifiedClarifyAgent(OpenAIClient(...)), config={...})

    # 配置驱动工厂（clarify_agent 不可用时自动降级为 PASS Guard）
    guard = create_clarify_guard({"llm": {...}, "agent": {...}})
"""

from kare.template.clarify.adapters import (
    ctx_to_dialog_state,
    docs_to_candidates,
    facts_to_state,
    turns_to_history,
)
from kare.template.clarify.clarify_guard import (
    ChainedGuard,
    ClarifyGuard,
    ParallelGuard,
    create_clarify_guard,
)

__all__ = [
    "ChainedGuard",
    "ClarifyGuard",
    "ParallelGuard",
    "create_clarify_guard",
    "ctx_to_dialog_state",
    "docs_to_candidates",
    "facts_to_state",
    "turns_to_history",
]