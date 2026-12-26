"""⑤ 再创作Agent — 用中文作家思维「重述」译文

核心职责：充当「顶级母语作家」，将直译稿重述为自然的中文，
同时受"作者声音契约"约束（归化不等于网文化/同质化）。

重要工程承诺（2026-12 根修）：
- 绝不使用 ``source_text[:3000]`` 式静默截断；
  超长文本按段落块配对分块重述后顺序拼接，保证全文覆盖。
- 必须传入英文原文供再创参考（早期编排器键名漂移导致 source_text 为空，
  V2/V3 实际在盲改 V1 前 3000 字符）。
"""

from __future__ import annotations

from agent_core.base import AgentContext

from src.agents.base import BaseAgent, AgentResult
from src.utils.text_blocks import align_multi_blocks

_SYSTEM_PROMPT = (
    "你是一位顶级的中国作家兼文学译者。你的任务是在吃透英文原文与初译稿的基础上进行"
    "「再创作重述」——让文字像中文作家用母语写出来的，同时不丢失原文的事实与声音。\n\n"
    "核心原则：\n"
    "1. 英文原文是事实与意义的最终依据；初译稿只是参考，初译稿漏译或译错的地方必须按原文纠正\n"
    "2. 保留所有事实细节（人名、地名、事件顺序、数字、关键动作），不得只做局部片段的改写\n"
    "3. 句子结构全面重构为自然中文：重心后移、话题链、短句递进，消除翻译腔\n"
    "4. 严格遵守给定的「作者声音契约」：归化是降低阅读摩擦，不是把原著改写成当代网文\n"
    "5. 遇到原文有歧义之处，依语境做出最合理的选择；严禁在译文中加括号注释、译者说明或创作说明\n"
    "6. 保持与原文块对应的完整篇幅，只输出重述后的中文正文，不要输出任何开场白或总结"
)


class RewriterAgent(BaseAgent):
    """再创作Agent — 以中文作家思维重述（源文锚定 + 声音契约约束）"""

    agent_name = "rewriter"
    agent_description = "再创作：以中文作家思维重述译文，保留作者声音与时代语域"

    def rewrite(
        self,
        source_text: str,
        translator_output: str,
        style_hint: str = "让文字像中国作家写的一样自然",
        voice_contract: str = "",
        negative_memory: str = "",
        max_block_chars: int = 4200,
    ) -> AgentResult:
        """对完整初译稿进行创造性重述（超长自动配对分块，零截断）。"""
        blocks = align_multi_blocks(source_text, [translator_output], max_source_chars=max_block_chars)
        if not blocks:
            return AgentResult(
                success=True,
                data={"rewritten_text": "", "style": style_hint},
                context=self._last_context or AgentContext(self.agent_name, "none"),
            )

        texts: list[str] = []
        contexts: list[AgentContext] = []
        n_blocks = len(blocks)
        for i, (src_blk, (tgt_blk,)) in enumerate(blocks):
            prompt = self._build_rewrite_prompt(
                src_blk, tgt_blk, style_hint,
                voice_contract=voice_contract,
                negative_memory=negative_memory,
                block_label=f"第 {i + 1}/{n_blocks} 部分（请完整覆盖本部分全部句子与段落）" if n_blocks > 1 else "",
            )
            text, ctx = self._call_llm(
                system_prompt=_SYSTEM_PROMPT,
                user_prompt=prompt,
                temperature=0.7,
                scenario="literary",
                max_tokens=min(max(4096, len(tgt_blk) * 3 + 1500), 8192),
            )
            texts.append(text.strip())
            if ctx:
                contexts.append(ctx)

        merged_ctx = self._merge_contexts(contexts)
        self._last_context = merged_ctx
        return AgentResult(
            success=True,
            data={
                "rewritten_text": "\n\n".join(t for t in texts if t),
                "style": style_hint,
                "blocks_processed": n_blocks,
            },
            context=merged_ctx,
        )

    def _merge_contexts(self, contexts: list[AgentContext]) -> AgentContext:
        if not contexts:
            return getattr(self, "_last_context", None) or AgentContext(self.agent_name, "unknown")
        first = contexts[0]
        return AgentContext(
            agent_name=self.agent_name,
            model_key=first.model_key,
            input_tokens=sum(c.input_tokens for c in contexts),
            output_tokens=sum(c.output_tokens for c in contexts),
            cost_usd=sum(c.cost_usd for c in contexts),
        )

    def _build_rewrite_prompt(
        self,
        source_text: str,
        translator_output: str,
        style_hint: str,
        voice_contract: str = "",
        negative_memory: str = "",
        block_label: str = "",
    ) -> str:
        src_section = source_text if source_text.strip() else "（本块未提供英文原文，请严格依据初译稿重述，不得增删情节）"
        vc_block = f"## 作者声音契约（必须遵守）\n{voice_contract}\n\n" if voice_contract else ""
        mem_block = f"{negative_memory}\n\n" if negative_memory else ""
        label = f"（{block_label}）" if block_label else ""

        return f"""以下是同一文学片段的英文原文与初译稿{label}：

## 英文原文（事实与声音的最终依据）

{src_section}

## 初译稿（参考用，保留事实骨架）

{translator_output}

---

### 风格指引：{style_hint}

{vc_block}{mem_block}### 具体要求：
1. 对照原文核实所有事实、人名、数字与事件细节，初译稿若有遗漏必须补回
2. 用中文作家的思维重新讲述，而非逐句替换同义词
3. 保留作者独特的节奏、朴素感与比喻异质性；不要一味追求"华丽成语"或"当代网感"
4. 直接输出本部分的完整中文正文，不要任何说明文字

开始重述："""

    def _default_prompt(self) -> tuple[str, str]:
        return (
            "你是一位顶级的中国作家，擅长用母语重述外国文学。",
            "请以中文作家的思维重新讲述以下段落。"
        )

    def execute(self, query: str = "") -> AgentResult:
        """兼容BaseAgent接口"""
        return self.rewrite(
            source_text="",
            translator_output=query,
            style_hint="让文字像中国作家写的一样自然",
        )
