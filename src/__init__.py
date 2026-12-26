"""多智能体文学翻译流水线

惰性导出：仅在真正访问流水线类时才加载 agent_core / 重依赖，
使 src.utils 下的确定性工具（质量门槛、声音契约、分块）可独立零重依赖使用。
"""

from __future__ import annotations

__version__ = "0.3.0"

_LAZY_EXPORTS = {
    "AssetStore": ("src.assets.schema", "AssetStore"),
    "TermEnforcer": ("src.assets.term_enforcer", "TermEnforcer"),
    "ModelRegistry": ("src.models.registry", "ModelRegistry"),
    "TranslationPipeline": ("src.pipeline.orchestrator", "TranslationPipeline"),
    "PipelineStage": ("src.pipeline.orchestrator", "PipelineStage"),
    "PipelineResult": ("src.pipeline.orchestrator", "PipelineResult"),
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        import importlib
        mod_name, attr = _LAZY_EXPORTS[name]
        val = getattr(importlib.import_module(mod_name), attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
