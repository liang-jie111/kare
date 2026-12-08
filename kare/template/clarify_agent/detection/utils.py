"""通用工具：健壮 JSON 解析。"""
import json
import re


def parse_json_output(text: str) -> dict:
    """从 LLM 输出中解析 JSON，容忍 markdown 代码块和前后杂质。"""
    if text is None:
        raise ValueError("LLM 输出为空")
    text = text.strip()
    # 去掉 ```json ... ``` 包裹
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            raise
        return json.loads(m.group(0))