# ClarifyAgent Detection

**对话澄清策略判别智能体** — 判断 AI 助手的下一轮回复应该采用哪种澄清策略。

## 快速开始

```bash
# 离线 Mock 演示
python main.py

# 真实 LLM 演示（Qwen3-30B-A3B via SGLang）
PYTHONPATH=_vendor python main.py --real
```

## 四种澄清策略

| 标签 | 策略 | 场景 |
|:----:|:----:|:-----|
| `no_clarify` | ✅ 直接回答 | 信息足够，低风险 |
| `clarify_followup` | ❓ 追问 | 缺槽位，需用户补充 |
| `clarify_confirm` | ❔ 反问 | 指代不明 / 高风险，需确认 |
| `mixed_clarify` | ❓❔ 混合 | 同时需确认和补充信息 |

## 架构

3 阶段流水线：**LLM 分类 → 规则守卫 → 回复生成**

详见 [ARCHITECTURE.md](ARCHITECTURE.md)（含完整的架构图）。

## 评测

在 clariQ 数据集（299 条）上：

| 配置 | 准确率 | 加权 F1 |
|:----|:-----:|:-------:|
| 不传 topic_desc（推荐） | **67.56%** | **72.96%** |