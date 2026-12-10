"""τ²-Bench × KARE GTR 最简评测（应用层，不含业务框架设计）。

- `talker_tau.py`：TauTalker（单次 LLM 决策「回复 | 调一个工具」）
- `app.py`      ：TauGuard（pass-through）+ 事件循环桥 + 全局 Agent 装配 + 工厂
- `agent_tau.py`：KareTauAgent（τ HalfDuplexAgent 适配器）
- `tau_run.py`  ：评测脚本（tau2 runner 三层集成）
"""