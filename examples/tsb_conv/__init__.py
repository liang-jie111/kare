"""TSB 风格最小实现：演示 kare 骨架如何被业务填充。

这是一个**最小可运行**的示例——不是真实 TSB 客服，而是展示：
1. 业务方如何实现 kare.core 的协议（Guard/Talker/Reasoner/Tool/Store）
2. 三层如何协作跑通一轮完整对话
3. SessionContext 如何作为快慢解耦媒介（Reasoner 写、Talker 读）

运行：
    python -m examples.tsb_conv.app
    # 或 python examples/tsb_conv/app.py
"""