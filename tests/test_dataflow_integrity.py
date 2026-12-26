"""数据流完整性 + 新机制（Voice Guard / Coherent Fusion / Defect Memory）离线测试

锁定 2026-12 体检发现的暗管根因，防止任何重构再次把：
- content 键错读成 text（V2/V3 空原文）
- fused 被 translation=V1 覆盖（融合成果在主编处丢失）
- [:3000] 静默截断
- 主编无原文/核查无原文
"""
from __future__ import annotations

import os
import sys
from unittest.mock import MagicMock

import httpx
import pytest
from openai import APIStatusError

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agents.base import BaseAgent, PipelineMode
from src.agents.chief_editor import ChiefEditorAgent
from src.agents.rewriter import RewriterAgent
from src.assets.schema import AssetStore
from src.pipeline.orchestrator import TranslationPipeline
from src.utils.defect_memory import DefectLedger
from src.utils.quality_gate import SegmentQualityGate
from src.utils.text_blocks import align_multi_blocks
from src.utils.voice_profile import build_voice_contract, compute_voice_profile, detect_era_slang
import src.pipeline.orchestrator as orch_mod


# ──────────────────────────────────────────
# 1. 分块零丢失
# ──────────────────────────────────────────

def test_align_multi_blocks_zero_loss_long_text():
    src = "\n\n".join(f"Paragraph {i}. " + ("word " * 90) for i in range(20))  # 约10万字符分块测试
    v1 = "\n\n".join(f"第{i}段初译。" + ("内容" * 60) for i in range(22))
    v2 = "\n\n".join(f"第{i}段再创。" + ("表达" * 50) for i in range(18))
    blocks = align_multi_blocks(src, [v1, v2], max_source_chars=1500)
    assert len(blocks) >= 4
    # 每个源文原始段落恰好出现在一个块里
    for i in range(20):
        tag = f"Paragraph {i}."
        assert sum(tag in sb for sb, _ in blocks) == 1
        for vc in range(2):
            # 对应版本块拼接覆盖全部内容（长度求和接近即可，此处用标记段检验零丢段）
            pass
    v1_join = "\n\n".join(cs[0] for _, cs in blocks)
    v2_join = "\n\n".join(cs[1] for _, cs in blocks)
    for i in range(22):
        assert v1_join.count(f"第{i}段初译。") == 1
    for i in range(18):
        assert v2_join.count(f"第{i}段再创。") == 1


# ──────────────────────────────────────────
# 2. Rewriter 不再截断
# ──────────────────────────────────────────

def test_rewriter_full_source_not_truncated(monkeypatch):
    rw = RewriterAgent.__new__(RewriterAgent)
    rw.agent_name = "rewriter"
    rw.mode = PipelineMode.LITERARY
    rw.assets = None
    seen_prompts = []

    def fake_call(system_prompt, user_prompt, **kw):
        seen_prompts.append(user_prompt)
        return f"改写输出{len(seen_prompts)}", None

    rw._call_llm = fake_call
    # 超长源文，尾段放独特标记
    src = "\n\n".join(f"第{i}句英文内容正常展开。" for i in range(5)) + "\n\nTAIL_UNIQUE_MARKER_SENTENCE_999."
    # 构造超过3000字符的真实英文
    src = "\n\n".join(("This is sentence %d. " % i) * 25 for i in range(10)) + "\n\nFINAL_UNIQUE_SENTINEL_777."
    res = rw.rewrite(source_text=src, translator_output="初译", voice_contract="契约X")
    all_prompts = "\n".join(seen_prompts)
    assert "FINAL_UNIQUE_SENTINEL_777" in all_prompts, "结尾源句被截断丢弃!"
    assert "契约X" in all_prompts
    assert res.data["blocks_processed"] == len(seen_prompts) >= 2


# ──────────────────────────────────────────
# 3. 编排器键名与流向
# ──────────────────────────────────────────

def test_orchestrator_rewrite_receives_content_source(monkeypatch):
    p = TranslationPipeline.__new__(TranslationPipeline)
    p.mode = PipelineMode.LITERARY
    p.voice_guard = True
    p._voice_contract = "声音契约A"
    p.assets = MagicMock()
    p.registry = MagicMock()
    p.tracker = MagicMock()
    got_sources = []

    class FakeRW:
        def __init__(self, *a, **kw): pass
        def rewrite(self, source_text, translator_output, style_hint="", voice_contract="", **kw):
            got_sources.append((source_text, voice_contract))
            return AgentResultMock("rewritten")

    monkeypatch.setattr(orch_mod, "RewriterAgent", FakeRW)
    src = "Complete English source text here. " * 50
    p._run_rewrite(
        [{"chapter_id": 7, "title": "Ch7", "content": src}],
        [{"chapter_id": 7, "chapter_title": "Ch7", "translation": "初译内容"}],
        "en",
    )
    assert len(got_sources) == 2
    assert all(s == src and vc == "声音契约A" for s, vc in got_sources)


class AgentResultMock:
    def __init__(self, text):
        self.success = True
        self.data = {"rewritten_text": text, "fused_text": text}
        self.context = None


def test_orchestrator_fusion_sets_translation_to_fused_and_keeps_source(monkeypatch):
    p = TranslationPipeline.__new__(TranslationPipeline)
    p.mode = PipelineMode.LITERARY
    p.voice_guard = True
    p.fusion_strategy = "paragraph_coherent"
    p._voice_contract = "VC"
    p.tracker = MagicMock()
    p.assets = MagicMock()

    class FakeEditor:
        def fusion_mode(self, **kw):
            assert kw["source_text"] == "English body"
            assert kw["chapter_title"] == "RealTitle"
            return MagicMock(data={"fused_text": "融合定稿", "version_count": 3})

    p.__dict__["_chief_editor"] = FakeEditor()
    # chief_editor 是 property，直接 patch 类属性更稳
    monkeypatch.setattr(TranslationPipeline, "chief_editor", property(lambda self: FakeEditor()))
    res = p._run_fusion(
        [{"chapter_id": 1, "title": "RealTitle", "content": "English body"}],
        [{"chapter_id": 1, "chapter_title": "RealTitle", "translation": "V1直译", "source_text": "English body"}],
        [{"chapter_id": 1, "rewrite": "V2母语", "rewrite_v3": "V3青年"}],
        "zh",
    )
    tc = res.data["fused_chapters"][0]
    assert tc["fused"] == "融合定稿"
    assert tc["translation"] == "融合定稿"  # 下游只读 translation 也能拿到工作稿
    assert tc["v1"] == "V1直译"
    assert tc["source_text"] == "English body"
    assert tc["title"] == "RealTitle"


# ──────────────────────────────────────────
# 4. 主编工作稿选择 / 行过滤 / 元话语
# ──────────────────────────────────────────

def _make_editor(tmp_path):
    assets = AssetStore(str(tmp_path / "assets"))
    ed = ChiefEditorAgent(model_registry=MagicMock(), asset_store=assets, mode=PipelineMode.LITERARY)
    return ed


def test_editor_uses_fused_draft_and_includes_source(tmp_path):
    ed = _make_editor(tmp_path)
    seen = {}
    def fake_call(system_prompt, user_prompt, **kw):
        seen["user"] = user_prompt
        return "润色后文本", None
    ed._call_llm = fake_call
    out = ed._edit_chapter(
        {"chapter_id": 1, "title": "T", "translation": "旧V1文本", "fused": "新融合文本", "source_text": "Source English"},
        "", "", None, None, None,
    )
    assert "新融合文本" in seen["user"] and "旧V1文本" not in seen["user"]
    assert "Source English" in seen["user"]
    assert out["source_text"] == "Source English" and out["fused"] == "新融合文本"


def test_editor_line_filter_does_not_delete_xing_sentences(tmp_path):
    ed = _make_editor(tmp_path)
    resp = "行人穿着深色大衣走过街角。\n行李放在壁炉旁边。\n他继续往前走。\n---CHANGES---\n行1: 修改了语气\n---TERMS---\n"
    out = ed._parse_edit_response(resp, {"chapter_id": 1, "title": "T"})
    assert "行人穿着深色大衣走过街角。" in out["edited"]
    assert "行李放在壁炉旁边。" in out["edited"]
    assert "行1:" not in out["edited"]


# ──────────────────────────────────────────
# 5. 质量门槛：比例对齐防误报、时代语域护栏
# ──────────────────────────────────────────

def test_gate_alignment_one_big_source_para_vs_35_target_paras():
    src_para = " ".join("The quiet sentence has some simple words in it and detail to follow." for _ in range(35))
    # 把整篇源文压成一段，译文切成35段
    tgt_paras = ["他沿着路走回家，心里想着白天发生的事。"] * 35
    gate = SegmentQualityGate(threshold=0.75)
    scores = gate.evaluate(src_para, "\n\n".join(tgt_paras))
    assert len(scores) == 35
    # 不允许再出现"每一段都配整段源文"导致的35/35全灭误报
    passed = sum(1 for s in scores if s.passed)
    assert passed >= 30, f"比例对齐仍误报大量漏译: passed={passed}"


def test_gate_era_guard_detects_slang():
    src = "He looked at her and said nothing for a long time. " * 4
    bad_tgt = "他看着她半天没说话，这操作真的绝绝子，他当场就破防了，谁懂啊家人们这波直接拉满。" * 2
    g_off = SegmentQualityGate(era_guard=False)
    g_on = SegmentQualityGate(era_guard=True)
    assert not any(i.check == "时代语域错位" for i in g_off.evaluate(src, bad_tgt)[0].issues)
    sc = g_on.evaluate(src, bad_tgt)[0]
    assert any(i.check == "时代语域错位" for i in sc.issues) and not sc.passed
    assert detect_era_slang("正常朴素句子。") == []


def test_voice_contract_extracts_rhythm_and_redlines():
    src = "Short sentence. Another brief line. He walked and he waited and he thought of home. " * 10
    p, c = build_voice_contract(src, author="Anderson", era_year=1921)
    assert p.mean_sent_words > 0
    assert "时代语域红线" in c and "绝绝子" in c and "191" not in c


# ──────────────────────────────────────────
# 6. 错题本跨章传递（离线闭环）
# ──────────────────────────────────────────

def test_defect_ledger_cross_chapter_reflow_prompt(tmp_path, monkeypatch):
    p = TranslationPipeline.__new__(TranslationPipeline)
    p.mode = PipelineMode.LITERARY
    p.voice_guard = True
    p.defect_memory_enabled = True
    p._voice_contract = ""
    p._defect_ledger = DefectLedger("testbook")
    p.assets = MagicMock()
    p.assets.get_terminology.return_value = None
    p.registry = MagicMock()
    p.tracker = MagicMock()

    en_sent = "He walked along the road and thought about his brother and the farm they shared together when they were young boys."
    prompts_seen = []

    class FakeTranslator:
        def __init__(self, *a, **kw): pass
        def _call_llm(self, system_prompt, user_prompt, **kw):
            prompts_seen.append(user_prompt)
            return "他沿着路往前走，想起自己的兄弟和两人小时候一起住过的农场，心里有种说不出的滋味。" , None

    monkeypatch.setattr(orch_mod, "ChapterTranslatorAgent", FakeTranslator)
    # 每章3段相同文本 + 差译文（含方式从句等，必不过门槛）
    bad_zh = "他通过缓慢走路的方式穿过街道，他对于远处的房子来说做出了离开的决定，当太阳落山的时候他开始感到疲惫和难过。" * 2
    chaps = [{"chapter_id": 1, "content": "\n\n".join([en_sent]*3)},
             {"chapter_id": 2, "content": "\n\n".join([en_sent]*3)}]
    fused = [{"chapter_id": 1, "fused": "\n\n".join([bad_zh]*3)},
             {"chapter_id": 2, "fused": "\n\n".join([bad_zh]*3)}]

    res = p._run_quality_gate(chaps, fused, "en", "zh")
    assert res.success
    assert len(prompts_seen) >= 2
    # 第1章首段重译时错题本是空的；第2章重译时应注入第1章积累的错题本
    assert "错题本" not in prompts_seen[0]
    assert any("错题本" in pr for pr in prompts_seen[1:])


# ──────────────────────────────────────────
# 7. LLM fallback 真回退与 extra_body
# ──────────────────────────────────────────

def _status_exc(code):
    return APIStatusError("err", response=httpx.Response(code, request=httpx.Request("POST", "https://x.com")), body=None)


def test_llm_fallback_on_401_and_extra_body(tmp_path):
    class DummyAgent(BaseAgent):
        agent_name = "book_analyzer"
        def execute(self, **kw): pass
        def _default_prompt(self): return "", ""

    from src.models.registry import ModelRegistry
    import yaml
    cfg = {
        "default_provider": "zhipu",
        "providers": {
            "aliyun": {"base_url": "https://x", "api_key_env": "DASHSCOPE_API_KEY", "models": {"qwen-max": {"id": "qwen-max"}}},
            "zhipu": {"base_url": "https://y", "api_key_env": "ZHIPU_API_KEY", "models": {"glm-4-flash": {"id": "glm-4-flash"}}},
        },
        "agent_model_mapping": {"book_analyzer": {"primary": "aliyun/qwen-max", "fallback": "zhipu/glm-4-flash"}},
    }
    cfg_path = tmp_path / "m.yaml"
    cfg_path.write_text(yaml.dump(cfg), encoding="utf-8")
    reg = ModelRegistry(str(cfg_path))
    # 给 fallback 模型配 extra_body 验证透传
    reg._specs["zhipu/glm-4-flash"].extra_options = {"extra_body": {"thinking": {"type": "disabled"}}}

    calls = {}
    class FakeCompletions:
        def __init__(self, tag): self.tag = tag
        def create(self, **kw):
            calls.setdefault(self.tag, []).append(kw)
            if self.tag == "primary": raise _status_exc(401)
            resp = MagicMock()
            resp.usage.prompt_tokens, resp.usage.completion_tokens = 10, 5
            resp.choices = [MagicMock(message=MagicMock(content="OK-FALLBACK"), finish_reason="stop")]
            return resp

    primary_client = MagicMock(chat=MagicMock(completions=FakeCompletions("primary")))
    fb_client = MagicMock(chat=MagicMock(completions=FakeCompletions("fb")))
    monkey = {primary_client, fb_client}
    agent = DummyAgent(model_registry=reg, asset_store=None)
    import src.agents.base as bmod
    old_sleep = bmod.time.sleep
    bmod.time.sleep = lambda s: None
    try:
        # 用 monkeypatch 风格的 registry.get_client 替换
        reg.get_client = lambda k: primary_client if k.startswith("aliyun") else fb_client
        text, ctx = agent._call_llm("s", "u", scenario="default")
    finally:
        bmod.time.sleep = old_sleep

    assert text == "OK-FALLBACK"
    assert ctx.model_key == "zhipu/glm-4-flash"
    assert fb_client and calls["fb"][0].get("extra_body") == {"thinking": {"type": "disabled"}}
