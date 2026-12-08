"""kare: 通用会话引擎基础框架。

提供客服/对话机器人的基础能力，**不含任何业务层设计**（见 CLAUDE.md）。
业务方通过实现 core 协议构建自己的会话服务。

子模块：
- `kare.core`      — 会话引擎骨架（协议 + 编排），三层架构 Guard-Talker-Reasoner
- `kare.scheduler` — Reasoner 任务调度与资源治理（通用后台任务调度内核）
- `kare.tool`      — 基础工具层（LLM / Embedding / ES·向量·KG 检索 / CLI 对话）
- `kare.template`  — 可复用参考实现（RagTalker 等模板组件）
- `kare.utils`     — 通用工具（配置加载等）
"""

__version__ = "0.1.0"