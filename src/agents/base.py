"""翻译流水线Agent基类 — 继承自agent-core，扩展翻译专属能力

v0.2.0: Agent基础设施从 agent_core 继承
- TranslatorAgent 继承 agent_core.BaseAgent，注入翻译专属知识
- PipelineMode 保留在翻译项目内
- BaseAgent 重导出为 TranslatorAgent（向后兼容）
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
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
from src.models.registry import ModelRegistry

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


def _is_fallback_worthy_error(exc: Exception) -> bool:
    """判断该错误是否意味着当前模型通道不可用、应立即切换备用模型。

    覆盖：401/403 key 被封或无权限、402 欠费、404 模型不存在、
    以及 DashScope 常见的 Arrearage/blocked 业务报错。
    """
    if isinstance(exc, APIStatusError) and exc.status_code in (401, 402, 403, 404):
        return True
    msg = str(exc).lower()
    return any(k in msg for k in ("arrearage", "api-key is blocked", "insufficient balance",
                                  "余额不足", "欠费", "invalid api-key"))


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
        # cwd 无关性：底座默认读相对路径 config/models.yaml，从非仓库目录实例化时会 FileNotFoundError
        if model_registry is None:
            import os
            if not os.path.exists("config/models.yaml"):
                repo_models = Path(__file__).resolve().parents[2] / "config" / "models.yaml"
                if repo_models.exists():
                    model_registry = ModelRegistry(str(repo_models))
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

    def _fallback_model_keys(self, scenario: str, primary_key: str) -> list[str]:
        """读取 YAML 中配置的 fallback（agent_core 底座未消费该字段，在此补实）。"""
        cfg = getattr(self.registry, "config", None)
        if not isinstance(cfg, dict):
            return []
        mapping = (cfg.get("agent_model_mapping") or {}).get(self.agent_name, {})
        if not isinstance(mapping, dict):
            return []
        raw = mapping.get(f"{scenario}_fallback", mapping.get("fallback"))
        candidates = raw if isinstance(raw, list) else ([raw] if raw else [])
        out = []
        for k in candidates:
            if isinstance(k, str) and k and k != primary_key and k not in out:
                # 确保在 providers 中真实注册
                if isinstance(getattr(self.registry, "_specs", None), dict) and k not in self.registry._specs:
                    continue
                out.append(k)
        return out

    def _do_chat_call(
        self, client, model_key: str, spec, system_prompt: str, user_prompt: str,
        temperature: float, max_tokens: int,
    ) -> tuple[str, AgentContext]:
        kwargs = dict(
            model=spec.model_id,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        extra_opts = getattr(spec, "extra_options", None)
        if isinstance(extra_opts, dict) and isinstance(extra_opts.get("extra_body"), dict):
            kwargs["extra_body"] = extra_opts["extra_body"]

        response = client.chat.completions.create(**kwargs)
        usage = getattr(response, "usage", None)
        input_tokens = getattr(usage, "prompt_tokens", 0) or 0
        output_tokens = getattr(usage, "completion_tokens", 0) or 0
        try:
            cost = self.registry.estimate_cost(model_key, input_tokens, output_tokens)
        except Exception:
            cost = 0.0

        choice0 = response.choices[0]
        finish_reason = getattr(choice0, "finish_reason", None)
        finish_reason = finish_reason if isinstance(finish_reason, str) else ""
        if finish_reason == "length":
            logger.warning("[%s] 模型输出触及 max_tokens 上限(%s)，本段可能被截断!", self.agent_name, max_tokens)

        context = AgentContext(
            agent_name=self.agent_name,
            model_key=model_key,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost,
            metadata={"finish_reason": finish_reason},
        )
        self._last_context = context
        return choice0.message.content or "", context

    def _call_llm(
        self,
        system_prompt: str,
        user_prompt: str,
        scenario: str = "default",
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ):
        """LLM统一接口 — 瞬时故障指数退避重试 + 备用模型真回退 + extra_body 支持

        回退触发条件（不掩盖 400 提示词格式错误）：
        - 主模型瞬时故障(429/5xx/网络)重试耗尽；或
        - 主模型返回 401/402/403/404、欠费/封禁/余额不足 → 立即切换 fallback。
        """
        client, model_key, spec = self.get_client(scenario)
        fallbacks = self._fallback_model_keys(scenario, model_key)
        candidates: list[tuple] = [(client, model_key, spec)]
        for fk in fallbacks:
            try:
                fclient = self.registry.get_client(fk)
                fspec = self.registry.get_spec(fk)
                if fspec is not None:
                    candidates.append((fclient, fk, fspec))
            except Exception:
                continue

        sys_prompt = self._inject_knowledge(system_prompt)
        last_err: Optional[Exception] = None

        for c_idx, (c_client, c_key, c_spec) in enumerate(candidates):
            has_next_model = c_idx < len(candidates) - 1
            for attempt in range(LLM_MAX_RETRIES + 1):
                try:
                    return self._do_chat_call(
                        c_client, c_key, c_spec, sys_prompt, user_prompt,
                        temperature=temperature, max_tokens=max_tokens,
                    )
                except Exception as e:
                    last_err = e
                    if _is_transient_llm_error(e):
                        if attempt < LLM_MAX_RETRIES:
                            wait = LLM_BACKOFF_BASE ** attempt
                            logger.warning(
                                "[%s] LLM瞬时故障(%s)，第%d/%d次重试，%.0fs后重发 | 模型=%s",
                                self.agent_name, type(e).__name__,
                                attempt + 1, LLM_MAX_RETRIES, wait, c_key,
                            )
                            time.sleep(wait)
                            continue
                        # 重试耗尽：有备用模型则切换，否则抛出原异常
                        if has_next_model:
                            logger.warning("[%s] 主模型 %s 重试耗尽，切换备用模型 %s", self.agent_name, c_key, candidates[c_idx + 1][1])
                            break
                        raise
                    # 非瞬时错误：仅在"通道不可用"类错误且存在备用模型时切换
                    if has_next_model and _is_fallback_worthy_error(e):
                        logger.warning(
                            "[%s] 当前模型通道不可用(%s: %s)，切换备用模型 %s",
                            self.agent_name, type(e).__name__, str(e)[:80], candidates[c_idx + 1][1],
                        )
                        break
                    raise
        if last_err:
            raise last_err
        raise RuntimeError("unreachable")  # pragma: no cover

__all__ = [
    "BaseAgent",
    "AgentContext",
    "AgentResult",
    "PipelineMode",
]
