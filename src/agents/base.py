"""翻译流水线Agent基类 — 继承自agent-core，扩展翻译专属能力

v0.2.0: Agent基础设施从 agent_core 继承
- TranslatorAgent 继承 agent_core.BaseAgent，注入翻译专属知识
- PipelineMode 保留在翻译项目内
- BaseAgent 重导出为 TranslatorAgent（向后兼容）
"""

from __future__ import annotations

import logging
import time
from enum import Enum
from typing import Optional

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)

from agent_core.base import BaseAgent as CoreBaseAgent, AgentContext, AgentResult
from agent_core import ModelRegistry

from src.assets.schema import AssetStore

logger = logging.getLogger(__name__)

# ── LLM 调用韧性参数 ──
# 免费档/共享端点瞬时故障(500/502/503/429/超时)高发，一次抖动不该毁掉
# 整轮20分钟的流水线：指数退避重试，最多4次尝试。
LLM_MAX_RETRIES = 3
LLM_BACKOFF_BASE = 2.0  # 秒：2s → 4s → 8s


def _is_transient_llm_error(exc: Exception) -> bool:
    """判断是否为可重试的瞬时性错误"""
    if isinstance(exc, (APIConnectionError, APITimeoutError,
                        RateLimitError, InternalServerError)):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code in (429, 500, 502, 503, 504)
    return False


class PipelineMode(str, Enum):
    """翻译模式"""
    LITERARY  = "literary"
    LEGAL     = "legal"
    ACADEMIC  = "academic"

    @property
    def temperature_range(self) -> tuple[float, float]:
        return {
            PipelineMode.LITERARY:  (0.4, 0.7),
            PipelineMode.LEGAL:     (0.1, 0.2),
            PipelineMode.ACADEMIC:  (0.2, 0.4),
        }[self]

    @property
    def allow_rewrite(self) -> bool:
        return self == PipelineMode.LITERARY

    @property
    def require_terminology_lock(self) -> bool:
        return self in (PipelineMode.LEGAL, PipelineMode.ACADEMIC)

    @property
    def use_back_translation_verify(self) -> bool:
        return self == PipelineMode.LEGAL


class BaseAgent(CoreBaseAgent):
    """翻译流水线Agent基类 — 继承agent-core，注入翻译专属知识

    向后兼容：原名 BaseAgent，实际继承自 agent_core.BaseAgent。
    """

    def __init__(
        self,
        model_registry: Optional[ModelRegistry] = None,
        asset_store: Optional[AssetStore] = None,
        mode: Optional[str | PipelineMode] = None,
    ):
        if isinstance(mode, str):
            mode = PipelineMode(mode)
        elif mode is None:
            mode = PipelineMode.LITERARY
        super().__init__(
            model_registry=model_registry,
            asset_store=asset_store,
            mode=mode.value,
        )
        self.mode: PipelineMode = mode

    def _inject_knowledge(self, system_prompt: str) -> str:
        """注入翻译专属知识：共享知识库 + 模式专属知识"""
        if not self.assets or not isinstance(self.assets, AssetStore):
            return system_prompt

        knowledge_block = self.assets.get_knowledge_prompt_block()
        if knowledge_block and len(knowledge_block) > 50:
            system_prompt = f"""{system_prompt}

## 📚 共享翻译技能知识（所有Agent必须遵循）
{knowledge_block}"""

        if self.mode == PipelineMode.LEGAL:
            legal_block = self.assets.get_legal_knowledge_block()
            if legal_block:
                system_prompt = f"""{system_prompt}

## ⚖️ 法律翻译专业技能知识（法律模式强制遵循）
{legal_block}"""
        elif self.mode == PipelineMode.ACADEMIC:
            academic_block = self.assets.get_academic_knowledge_block()
            if academic_block:
                system_prompt = f"""{system_prompt}

## 🎓 学术翻译专业技能知识（学术模式强制遵循）
{academic_block}"""

        return system_prompt

    def _call_llm(
        self,
        system_prompt: str,
        user_prompt: str,
        scenario: str = "default",
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ):
        """LLM统一接口 — 瞬时故障指数退避重试外壳

        v0.2.0: _call_llm主体(客户端获取/知识注入/成本记录)已移入
        agent_core.BaseAgent，此处仅包装韧性重试：
        免费档/共享端点的500/429/超时不该杀死整轮20分钟的流水线。
        """
        for attempt in range(LLM_MAX_RETRIES + 1):
            try:
                return super()._call_llm(
                    system_prompt, user_prompt,
                    scenario=scenario,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            except Exception as e:
                if not _is_transient_llm_error(e) or attempt == LLM_MAX_RETRIES:
                    raise
                wait = LLM_BACKOFF_BASE ** attempt
                logger.warning(
                    "[%s] LLM瞬时故障(%s)，第%d/%d次重试，%.0fs后重发 | 场景=%s",
                    self.agent_name, type(e).__name__,
                    attempt + 1, LLM_MAX_RETRIES, wait, scenario,
                )
                time.sleep(wait)
        raise RuntimeError("unreachable")  # pragma: no cover

__all__ = [
    "BaseAgent",
    "AgentContext",
    "AgentResult",
    "PipelineMode",
]
