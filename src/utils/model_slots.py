"""极简模型槽位（Model Slots）— 面向用户的 4 角色配置抽象

设计动机（2026-12 方向调整）：
单模型能力已足够强，不再默认把 7~9 个内部 Agent 全部暴露给用户。
用户只需要理解并选择 4 个逻辑槽位：
  - translator: 主译手（质量与文学感的核心，预算应主要花在它身上）
  - checker:    独立核查眼（用于单次交付盲区补位，推荐与主译跨厂商/跨系列）
  - editor:     主编与局部修补（只修被查出的点，不默认全篇重磨）
  - analyst:    分析轻活（全书分析、术语表、知识抽取，用最便宜快的模型）

底层内部 7 个 Agent 的 mapping 由本模块自动展开：
  - 若 YAML 顶层包含 `slots:`，自动展开为 `agent_model_mapping`；
  - 若同时显式写了 `agent_model_mapping`，显式项优先（向后兼容旧配置）。
"""
from __future__ import annotations

import copy
from typing import Any

# 每个槽位对应的内部 Agent 列表
SLOT_TO_AGENTS: dict[str, list[str]] = {
    "translator": ["chapter_translator", "rewriter"],
    "checker": ["fact_checker"],
    "editor": ["chief_editor"],
    "analyst": ["book_analyzer", "term_stylist", "knowledge_extractor"],
}

SLOT_DESCRIPTIONS: dict[str, str] = {
    "translator": "主译手（直译/深度再创）",
    "checker": "独立核查眼（事实/漏译/一致性）",
    "editor": "主编与局部修补",
    "analyst": "分析/术语/知识抽取轻活",
}


def normalize_slot_value(value: str | dict[str, Any]) -> dict[str, str]:
    """把 'provider/model' 简写或字典统一为含 primary/default/literary 的映射。"""
    if isinstance(value, str):
        if "/" not in value:
            raise ValueError(f"槽位模型需为 'provider/model' 形式，收到: {value!r}")
        return {"primary": value, "default": value, "literary": value}
    if not isinstance(value, dict):
        raise ValueError(f"非法槽位配置: {value!r}")
    out = {k: v for k, v in value.items() if isinstance(v, str) and k != "rationale"}
    primary = out.get("primary") or out.get("default") or out.get("literary")
    if not primary:
        raise ValueError(f"槽位字典需包含 primary/default/literary 之一: {value!r}")
    out.setdefault("primary", primary)
    out.setdefault("default", primary)
    out.setdefault("literary", out.get("default", primary))
    if "fallback" in out:
        out.setdefault("literary_fallback", out["fallback"])
    return out


def expand_slots_config(cfg: dict[str, Any] | None, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """展开顶层 `slots` 到 `agent_model_mapping`，并应用运行时 overrides。

    overrides 形如 {"translator": "zhipu/glm-4.5-flash", ...}，值为 None 或空字符串的键忽略。
    不修改传入的原始字典。
    """
    cfg = copy.deepcopy(cfg or {})
    slots = dict(cfg.get("slots") or {})
    for k, v in (overrides or {}).items():
        if v:
            slots[k] = v
    if not slots:
        return cfg

    explicit_mapping = cfg.get("agent_model_mapping", {}) or {}
    merged: dict[str, Any] = {}
    for slot_name, agent_names in SLOT_TO_AGENTS.items():
        if slot_name not in slots or slots[slot_name] in (None, ""):
            continue
        norm = normalize_slot_value(slots[slot_name])
        for agent_name in agent_names:
            entry = dict(norm)
            # compare 场景（多候选对照）跟随主译或允许显式 compare 覆盖
            if slot_name == "translator" and "compare" in norm:
                entry["compare"] = norm["compare"]
            merged[agent_name] = entry
    # 显式 agent_model_mapping 优先，保证旧配置文件行为完全不变
    for agent_name, mval in explicit_mapping.items():
        merged[agent_name] = mval

    cfg["agent_model_mapping"] = merged
    if overrides:
        cfg["slots"] = slots
    return cfg
