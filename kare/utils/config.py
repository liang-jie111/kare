"""配置加载工具（kare.utils）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


def load_config(config_path: str) -> Dict[str, Any]:
    """读取 JSON 配置文件。

    Args:
        config_path: 配置文件路径（相对当前工作目录或绝对路径）。

    Returns:
        配置字典。
    """
    return json.loads(Path(config_path).read_text(encoding="utf-8"))