"""离线单元测试：4 槽位配置展开、ModelRegistry 兼容与 doctor 探活状态分类（不访问真实网络）。"""
from __future__ import annotations

import io
import json
import os
import urllib.error
from pathlib import Path

import pytest
import yaml

from src.utils.model_slots import SLOT_TO_AGENTS, expand_slots_config
from src.utils.preflight import ping_model, run_doctor
from src.models.registry import ModelRegistry

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_expand_slots_covers_all_seven_agents():
    cfg = {
        "slots": {
            "translator": "deepseek/deepseek-chat",
            "checker": "zhipu/glm-4-flash",
            "editor": "deepseek/deepseek-chat",
            "analyst": "zhipu/glm-4-flash",
        },
        "agent_model_mapping": {},
    }
    out = expand_slots_config(cfg)
    m = out["agent_model_mapping"]
    for agents in SLOT_TO_AGENTS.values():
        for a in agents:
            assert a in m
    assert m["chapter_translator"]["primary"] == "deepseek/deepseek-chat"
    assert m["fact_checker"]["primary"] == "zhipu/glm-4-flash"
    # 原字典不被修改
    assert cfg["agent_model_mapping"] == {}


def test_explicit_agent_mapping_takes_precedence_and_overrides_apply():
    cfg = {
        "slots": {"translator": "a/m1", "checker": "a/m2", "editor": "a/m1", "analyst": "a/m2"},
        "agent_model_mapping": {"fact_checker": {"primary": "b/m9", "default": "b/m9"}},
    }
    out = expand_slots_config(cfg, overrides={"translator": "c/m3"})
    assert out["agent_model_mapping"]["chapter_translator"]["primary"] == "c/m3"
    assert out["agent_model_mapping"]["fact_checker"]["primary"] == "b/m9"


def test_profile_files_have_valid_slots_and_models():
    for name in ["free_glm.yaml", "balanced_zh.yaml", "literary_pro.yaml"]:
        p = REPO_ROOT / "config" / "profiles" / name
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
        eff = expand_slots_config(raw)
        for slot, val in raw["slots"].items():
            prim = val["primary"] if isinstance(val, dict) else val
            prov, mkey = prim.split("/", 1)
            assert mkey in eff["providers"][prov]["models"], f"{name}: {prim} 未在 models 声明"
        # ModelRegistry 直接加载带 slots 的 YAML 后也能查到全部映射
        reg = ModelRegistry(str(p))
        for a in ["chapter_translator", "fact_checker", "chief_editor", "book_analyzer"]:
            model_key, spec = reg.get_agent_model(a, "literary")
            assert "/" in model_key and spec is not None


def _fake_response(obj: dict):
    class _R:
        def read(self):
            return json.dumps(obj).encode("utf-8")
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
    return _R()


def _minimal_cfg(tmp_path: Path) -> str:
    cfg = {
        "default_provider": "provA",
        "providers": {
            "provA": {
                "base_url": "https://prov-a.example/v1",
                "api_key_env": "FAKE_PROVA_KEY",
                "models": {"m-main": {"id": "m-main-id"}, "m-fast": {"id": "m-fast-id"}},
            },
            "provB": {
                "base_url": "https://prov-b.example/v1",
                "api_key_env": "FAKE_PROVB_KEY",
                "models": {"m-check": {"id": "m-check-id"}},
            },
        },
        "slots": {"translator": "provA/m-main", "checker": "provB/m-check", "editor": "provA/m-main", "analyst": "provA/m-fast"},
    }
    p = tmp_path / "slots_cfg.yaml"
    p.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return str(p)


def test_doctor_classifies_auth_model_and_ok(tmp_path, monkeypatch):
    cfg_path = _minimal_cfg(tmp_path)
    monkeypatch.setenv("FAKE_PROVA_KEY", "fake-key-a")
    monkeypatch.setenv("FAKE_PROVB_KEY", "fake-key-b")

    def fake_urlopen(req, timeout=30):
        body = json.loads(req.data.decode("utf-8"))
        mid = body["model"]
        if mid == "m-main-id":
            return _fake_response({"choices": [{"message": {"content": "OK"}}]})
        if mid == "m-check-id":
            raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", hdrs=None,
                                         fp=io.BytesIO(b'{"error":{"code":"1000","message":"API-key is blocked"}}'))
        return _fake_response({"choices": [{"message": {"content": "OK"}}]})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    rep = run_doctor(cfg_path)
    assert rep["translator_usable"] is True
    assert rep["checker_cross_vendor"] is True
    checker_row = next(r for r in rep["slots"] if r["slot"] == "checker")
    assert checker_row["checks"][0]["status"] == "AUTH_BLOCKED_OR_INVALID"

    # 切换主译模型名为不存在的模型 -> MODEL_ID_INVALID，主译不可用返回 False
    def fake_urlopen_400(req, timeout=30):
        body = json.loads(req.data.decode("utf-8"))
        if body["model"] == "m-main-id":
            raise urllib.error.HTTPError(req.full_url, 400, "Bad Request", hdrs=None,
                                         fp=io.BytesIO(b'{"error":{"code":"model_not_found","message":"The model does not exist"}}'))
        return _fake_response({"choices": [{"message": {"content": "OK"}}]})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen_400)
    rep2 = run_doctor(cfg_path)
    assert rep2["translator_usable"] is False
    t_row = next(r for r in rep2["slots"] if r["slot"] == "translator")
    assert t_row["checks"][0]["status"] == "MODEL_ID_INVALID"


def test_cli_doctor_exit_codes(tmp_path, monkeypatch, capsys):
    import run_translation

    cfg_path = _minimal_cfg(tmp_path)
    monkeypatch.setenv("FAKE_PROVA_KEY", "fake-key-a")
    monkeypatch.setenv("FAKE_PROVB_KEY", "fake-key-b")
    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=30: _fake_response({"choices": [{"message": {"content": "OK"}}]}))

    rc = run_translation.main(["--models-config", cfg_path, "--doctor"])
    assert rc == 0
    assert "模型配置体检报告" in capsys.readouterr().out

    monkeypatch.delenv("FAKE_PROVA_KEY")
    rc2 = run_translation.main(["--models-config", cfg_path, "--doctor", "--no-ping"])
    assert rc2 == 1


def test_cli_slot_override_builds_effective_config(tmp_path, monkeypatch):
    import run_translation
    from src.pipeline.orchestrator import TranslationPipeline

    cfg_path = _minimal_cfg(tmp_path)
    monkeypatch.setenv("FAKE_PROVA_KEY", "fake-key-a")
    captured = {}

    class _DummyRes:
        stages = {}
        final_output = {"final_text": "测试译文"}
        success = True
        summary = "ok"
        total_duration_seconds = 1.0
        total_cost_usd = 0.0

    def fake_init(self, **kwargs):
        captured["models_config_path"] = kwargs.get("models_config_path")

    monkeypatch.setattr(TranslationPipeline, "__init__", fake_init)
    monkeypatch.setattr(TranslationPipeline, "run", lambda self, **kw: _async_wrap(_DummyRes()))

    src_file = tmp_path / "story.txt"
    src_file.write_text("Hello world, this is a tiny test story.", encoding="utf-8")
    out_dir = tmp_path / "out"

    rc = run_translation.main([
        "--file", str(src_file),
        "--models-config", cfg_path,
        "--translator-model", "provA/m-fast",
        "--checker-model", "provB/m-check",
        "--output", str(out_dir),
        "--no-rewrite",
    ])
    assert rc == 0
    eff_path = Path(captured["models_config_path"])
    assert eff_path.exists() and eff_path.name.startswith("wb_models_effective_")
    eff_cfg = yaml.safe_load(eff_path.read_text(encoding="utf-8"))
    assert eff_cfg["agent_model_mapping"]["chapter_translator"]["primary"] == "provA/m-fast"
    assert eff_cfg["agent_model_mapping"]["fact_checker"]["primary"] == "provB/m-check"


def _async_wrap(val):
    import asyncio
    return asyncio.sleep(0, result=val)
