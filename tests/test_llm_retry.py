#!/usr/bin/env python3
"""LLM 调用韧性测试：瞬时故障重试（_call_llm 指数退避）

背景：GLM 免费档全流水线验证在主编终审阶段撞上一次 500 内部错误，
因 _call_llm 无重试，整轮 20 分钟运行崩溃。本测试锁定修复行为：
1. 瞬时错误(500/502/503/504/429/连接/超时)：指数退避重试，恢复后成功
2. 瞬时错误耗尽重试次数：抛出原异常（不无限重试）
3. 非瞬时错误(400 等)：立即抛出，不浪费重试
4. _is_transient_llm_error 分类正确性
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from unittest.mock import patch, MagicMock

import httpx
from openai import APIConnectionError, APIStatusError, InternalServerError, RateLimitError

import src.agents.base as base_mod
from src.agents.base import BaseAgent, _is_transient_llm_error

PASS = FAIL = 0
def check(name: str, cond: bool, detail: str = ""):
    global PASS, FAIL
    if cond:
        PASS += 1; print(f"  ✅ {name}")
    else:
        FAIL += 1; print(f"  ❌ {name} {detail}")


def _run_checks() -> bool:
    global PASS, FAIL
    PASS = FAIL = 0
    # ── 测试1：瞬时错误分类 ──
    print("\n━━━ 测试1：_is_transient_llm_error 分类 ━━━")

    def status_error(code: int) -> APIStatusError:
        req = httpx.Request("POST", "https://api.example.com/v1/chat")
        resp = httpx.Response(status_code=code, request=req)
        return APIStatusError("err", response=resp, body=None)

    check("500 → 瞬时", _is_transient_llm_error(status_error(500)))
    check("502 → 瞬时", _is_transient_llm_error(status_error(502)))
    check("503 → 瞬时", _is_transient_llm_error(status_error(503)))
    check("504 → 瞬时", _is_transient_llm_error(status_error(504)))
    check("429 → 瞬时", _is_transient_llm_error(status_error(429)))
    check("400 → 非瞬时", not _is_transient_llm_error(status_error(400)))
    check("401 → 非瞬时", not _is_transient_llm_error(status_error(401)))
    check("InternalServerError → 瞬时", _is_transient_llm_error(
        InternalServerError("boom",
                            response=httpx.Response(500, request=httpx.Request("POST", "https://x.com")),
                            body=None)))
    check("APIConnectionError → 瞬时", _is_transient_llm_error(
        APIConnectionError(request=httpx.Request("POST", "https://x.com"))))
    check("RateLimitError → 瞬时", _is_transient_llm_error(
        RateLimitError("rate limited",
                       response=httpx.Response(429, request=httpx.Request("POST", "https://x.com")),
                       body=None)))
    check("ValueError → 非瞬时", not _is_transient_llm_error(ValueError("x")))

    # ── 测试2：瞬时错误重试后成功 ──
    print("\n━━━ 测试2：500两次后恢复 → 重试成功 ━━━")

    class DummyAgent(BaseAgent):
        agent_name = "dummy"
        def execute(self, **kwargs):
            raise NotImplementedError
        def _default_prompt(self):
            return "dummy system", "dummy user"

    def make_agent():
        agent = DummyAgent()
        return agent

    def fake_response():
        resp = MagicMock()
        resp.usage.prompt_tokens = 10
        resp.usage.completion_tokens = 5
        resp.choices = [MagicMock()]
        resp.choices[0].message.content = "重试后的成功响应"
        return resp

    # 场景A：前2次500，第3次成功
    agent = make_agent()
    calls = {"n": 0}
    def flaky_create(**kwargs):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise InternalServerError(
                "boom",
                response=httpx.Response(500, request=httpx.Request("POST", "https://x.com")),
                body=None)
        return fake_response()

    fake_client = MagicMock()
    fake_client.chat.completions.create = flaky_create

    with patch.object(base_mod, "LLM_BACKOFF_BASE", 0.0), \
         patch.object(base_mod.time, "sleep") as mock_sleep, \
         patch.object(agent, "get_client", return_value=(fake_client, "zhipu/glm-4-flash", MagicMock(model_id="glm-4-flash"))):
        text, ctx = agent._call_llm("sys", "user", scenario="literary")

    check("重试后返回成功文本", text == "重试后的成功响应", f"text={text!r}")
    check("共发起3次调用", calls["n"] == 3, f"calls={calls['n']}")
    check("退避sleep被调用2次", mock_sleep.call_count == 2, f"sleep={mock_sleep.call_count}")
    check("上下文记录了token", ctx.input_tokens == 10 and ctx.output_tokens == 5)

    # 场景B：第1次429，第2次成功（退避基数0）
    agent = make_agent()
    calls = {"n": 0}
    def flaky429(**kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RateLimitError(
                "too many requests",
                response=httpx.Response(429, request=httpx.Request("POST", "https://x.com")),
                body=None)
        return fake_response()

    fake_client = MagicMock()
    fake_client.chat.completions.create = flaky429

    with patch.object(base_mod, "LLM_BACKOFF_BASE", 0.0), \
         patch.object(base_mod.time, "sleep"), \
         patch.object(agent, "get_client", return_value=(fake_client, "zhipu/glm-4-flash", MagicMock(model_id="glm-4-flash"))):
        text, ctx = agent._call_llm("sys", "user")

    check("429一次后恢复成功", text == "重试后的成功响应" and calls["n"] == 2)

    # ── 测试3：瞬时错误耗尽 → 抛出 ──
    print("\n━━━ 测试3：持续500 → 耗尽重试后抛出 ━━━")

    agent = make_agent()
    calls = {"n": 0}
    def always500(**kwargs):
        calls["n"] += 1
        raise InternalServerError(
            "boom",
            response=httpx.Response(500, request=httpx.Request("POST", "https://x.com")),
            body=None)

    fake_client = MagicMock()
    fake_client.chat.completions.create = always500

    raised = False
    with patch.object(base_mod, "LLM_BACKOFF_BASE", 0.0), \
         patch.object(base_mod.time, "sleep") as mock_sleep, \
         patch.object(agent, "get_client", return_value=(fake_client, "zhipu/glm-4-flash", MagicMock(model_id="glm-4-flash"))):
        try:
            agent._call_llm("sys", "user")
        except InternalServerError:
            raised = True

    check("耗尽后抛出InternalServerError", raised)
    check("总共尝试4次(1+3重试)", calls["n"] == 4, f"calls={calls['n']}")
    check("重试间隔sleep共3次", mock_sleep.call_count == 3, f"sleep={mock_sleep.call_count}")

    # ── 测试4：非瞬时错误立即抛出 ──
    print("\n━━━ 测试4：400非瞬时 → 立即抛出不重试 ━━━")

    agent = make_agent()
    calls = {"n": 0}
    def bad_request(**kwargs):
        calls["n"] += 1
        raise status_error(400)

    fake_client = MagicMock()
    fake_client.chat.completions.create = bad_request

    raised = False
    with patch.object(base_mod, "LLM_BACKOFF_BASE", 0.0), \
         patch.object(base_mod.time, "sleep") as mock_sleep, \
         patch.object(agent, "get_client", return_value=(fake_client, "zhipu/glm-4-flash", MagicMock(model_id="glm-4-flash"))):
        try:
            agent._call_llm("sys", "user")
        except APIStatusError as e:
            raised = (e.status_code == 400)

    check("400立即抛出", raised)
    check("非瞬时错误只调用1次", calls["n"] == 1, f"calls={calls['n']}")
    check("非瞬时错误无sleep", mock_sleep.call_count == 0)

    # ── 测试5：正常路径无回归 ──
    print("\n━━━ 测试5：一次成功 → 零重试零sleep ━━━")

    agent = make_agent()
    fake_client = MagicMock()
    fake_client.chat.completions.create = MagicMock(return_value=fake_response())

    with patch.object(base_mod.time, "sleep") as mock_sleep, \
         patch.object(agent, "get_client", return_value=(fake_client, "zhipu/glm-4-flash", MagicMock(model_id="glm-4-flash"))):
        text, ctx = agent._call_llm("sys", "user")

    check("一次成功直接返回", text == "重试后的成功响应")
    check("正常路径无sleep", mock_sleep.call_count == 0)

    print("\n" + "═" * 40)
    print(f"测试结果: ✅ {PASS} 通过 / ❌ {FAIL} 失败")
    print("═" * 40)
    return FAIL == 0


def test_cwd_independent_default_agent(monkeypatch, tmp_path):
    """从任意工作目录实例化 Agent 都能正确找到默认 models.yaml。"""
    monkeypatch.chdir(tmp_path)
    class TAgent(BaseAgent):
        agent_name = "t"
        def execute(self, **kw): return None
        def _default_prompt(self): return "s", "u"
    a = TAgent()
    assert a.registry is not None


def test_all_checks():
    assert _run_checks(), f"{FAIL} 项断言失败"


if __name__ == "__main__":
    sys.exit(0 if _run_checks() else 1)
