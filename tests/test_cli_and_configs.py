"""开源开箱可用性回归测试：入口脚本、内置语料、模型配置无重复键与extra_body透传"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent

import sys
sys.path.insert(0, str(ROOT))

from run_translation import (  # noqa: E402
    check_primary_api_key,
    load_file_text,
    load_story,
    resolve_story_key,
)


def _load_no_dup(path: Path):
    class UniqueKeyLoader(yaml.SafeLoader):
        pass

    def construct_mapping(loader, node, deep=False):
        mapping = {}
        for k_node, v_node in node.value:
            k = loader.construct_object(k_node, deep=deep)
            if k in mapping:
                raise ValueError(f"duplicate key {k!r} at line {k_node.start_mark.line + 1} in {path.name}")
            mapping[k] = loader.construct_object(v_node, deep=deep)
        return mapping

    UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, construct_mapping)
    return yaml.load(path.read_text(encoding="utf-8"), Loader=UniqueKeyLoader)


def test_models_yaml_no_duplicate_keys():
    for name in ("models.yaml", "models_free_glm.yaml", "default.yaml"):
        data = _load_no_dup(ROOT / "config" / name)
        assert isinstance(data, dict)


def test_free_glm_config_extra_body_and_mapping():
    from src.models.registry import ModelRegistry

    reg = ModelRegistry(str(ROOT / "config" / "models_free_glm.yaml"))
    spec = reg.get_spec("zhipu/glm-4.5-flash")
    assert spec is not None
    assert spec.extra_options.get("extra_body", {}).get("thinking", {}).get("type") == "disabled"
    key, spec2 = reg.get_agent_model("chapter_translator", "literary")
    assert key.startswith("zhipu/") and spec2.model_id.startswith("glm-")
    # fallback 配置可被 BaseAgent 读取
    m = reg.config["agent_model_mapping"]["chapter_translator"]
    assert m.get("fallback", "").startswith("zhipu/")


def test_story_resolution_case_and_alias_insensitive():
    assert resolve_story_key("brothers") == "brothers"
    assert resolve_story_key("BROTHERS[2]") == "brothers"
    assert resolve_story_key("Free Man's Worship") == "free_mans_worship"
    with pytest.raises(KeyError):
        resolve_story_key("不存在的篇目xyz")


def test_bundled_story_and_file_loading(tmp_path):
    st = load_story("BROTHERS[2]", max_words=100)
    assert st["author"] == "Sherwood Anderson"
    assert len(st["text"].split()) == 100
    full = load_story("free_mans_worship")
    assert len(full["text"].split()) >= 500
    # 不受当前工作目录影响（内部使用绝对路径）
    p = tmp_path / "custom.txt"
    p.write_text("It was a dark and stormy night. " * 20, encoding="utf-8")
    assert len(load_file_text(str(p), max_words=30).split()) == 30


def test_api_key_precheck(monkeypatch):
    cfg = str(ROOT / "config" / "models_free_glm.yaml")
    monkeypatch.delenv("ZHIPU_API_KEY", raising=False)
    ok, hint = check_primary_api_key(cfg)
    assert not ok and "ZHIPU_API_KEY" in hint
    monkeypatch.setenv("ZHIPU_API_KEY", "dummy")
    ok2, _ = check_primary_api_key(cfg)
    assert ok2


def test_cli_requires_key_or_prints_help(monkeypatch, capsys):
    from run_translation import main

    monkeypatch.delenv("ZHIPU_API_KEY", raising=False)
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    # 指定 free_glm 配置且无 key 时返回码 2（不会发请求）
    rc = main(["--story", "brothers", "--models-config", str(ROOT / "config" / "models_free_glm.yaml")])
    assert rc == 2
    assert "ZHIPU_API_KEY" in capsys.readouterr().err


def test_evidence_backed_pipeline_defaults(tmp_path):
    """回测后确定的默认配置：未验证的提示护栏与错题本默认关闭，融合用源文锚定择优。"""
    from src.pipeline.orchestrator import TranslationPipeline
    pipe = TranslationPipeline(
        models_config_path=str(ROOT / "config" / "models_free_glm.yaml"),
        assets_dir=str(tmp_path / "assets"),
    )
    assert pipe.voice_guard is False
    assert pipe.defect_memory_enabled is False
    assert pipe.fusion_strategy == "sentence_mix"


def test_default_yaml_quality_gate_actually_consumed(tmp_path):
    import yaml as _yaml
    from src.pipeline.orchestrator import TranslationPipeline
    custom_cfg = _yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    custom_cfg["stages"]["quality_gate"]["threshold"] = 0.88
    custom_cfg["stages"]["quality_gate"]["max_rounds"] = 5
    cf = tmp_path / "custom_default.yaml"
    cf.write_text(_yaml.safe_dump(custom_cfg, allow_unicode=True), encoding="utf-8")
    pipe = TranslationPipeline(
        config_path=str(cf),
        models_config_path=str(ROOT / "config" / "models_free_glm.yaml"),
        assets_dir=str(tmp_path / "assets"),
    )
    thr, rounds, era_on = pipe._quality_gate_params()
    assert thr == 0.88 and rounds == 5 and era_on is True
