"""模型注册表 — 从 agent_core 继承，并支持顶层 `slots` 极简槽位配置。

v0.3.1: 支持 4 逻辑槽位（translator / checker / editor / analyst）自动展开为底层
agent_model_mapping；不含 slots 的传统配置行为完全不变。
"""

import yaml

from agent_core.models.registry import ModelRegistry as _CoreModelRegistry, ModelSpec
from src.utils.model_slots import expand_slots_config


class ModelRegistry(_CoreModelRegistry):
    def __init__(self, config_path: str = "config/models.yaml"):
        super().__init__(config_path)
        with open(config_path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        if raw.get("slots"):
            expanded = expand_slots_config(raw)
            self._agent_mapping = expanded.get("agent_model_mapping", self._agent_mapping)


__all__ = ["ModelRegistry", "ModelSpec"]
