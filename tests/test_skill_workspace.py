"""Skill 零 API 工作台端到端测试（纯本地确定性，不发起网络请求）"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "skill_workspace.py"


def _run(*cli_args):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *[str(a) for a in cli_args]],
        cwd=str(ROOT), capture_output=True, text=True, timeout=60,
    )


def test_skill_prepare_check_merge_zero_loss(tmp_path):
    src_file = tmp_path / "story.txt"
    # 构造 3 个自然段（含数字），总词数约 120
    src_file.write_text(
        "In 1921, Tom walked to the old mill and saw 14 birds.\n\n"
        "He had 3 apples in his coat and 2 letters from Mary.\n\n"
        "The river was cold, and 5 boats passed before dark.",
        encoding="utf-8",
    )
    wd = tmp_path / "work"
    r = _run("prepare", "--input", src_file, "--workdir", wd, "--chunk-words", 14,
             "--author", "Tester", "--era-year", 1921)
    assert r.returncode == 0, r.stderr
    manifest = json.loads((wd / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["chunk_count"] == 3
    assert "声音" in manifest["voice_contract"] or "契约" in manifest["voice_contract"]
    assert (wd / "TASK_FOR_AGENT.md").exists()

    # 合并缺块拒绝测试：只写前两块的译文
    fake_zh = ["1921年，汤姆走到老磨坊，看见14只鸟。", "他外套里有3个苹果和2封玛丽写来的信。", "河水很冷，天黑前驶过5艘船。"]
    for i in range(2):
        (wd / "translations" / f"chunk_{i+1:03d}.txt").write_text(fake_zh[i], encoding="utf-8")
    rm = _run("merge", "--workdir", wd, "--output", tmp_path / "should_not_exist.md")
    assert rm.returncode == 2
    assert "拒绝合并" in rm.stderr
    assert not (tmp_path / "should_not_exist.md").exists()

    # 补齐第三块后合并通过且零丢失
    (wd / "translations" / "chunk_003.txt").write_text(fake_zh[2], encoding="utf-8")
    rcheck = _run("check", "--workdir", wd)
    assert (wd / "reports" / "translation_chunk_001.json").exists()

    out_md = tmp_path / "out" / "final.md"
    rmerge = _run("merge", "--workdir", wd, "--output", out_md)
    assert rmerge.returncode == 0, rmerge.stderr
    content = out_md.read_text(encoding="utf-8")
    for z in fake_zh:
        assert z in content
    assert content.index(fake_zh[0]) < content.index(fake_zh[1]) < content.index(fake_zh[2])
    report = json.loads((wd / "merge_report.json").read_text(encoding="utf-8"))
    assert report["chunks_total"] == 3 and report["chunks_missing"] == 0


def test_skill_detects_slang_in_check(tmp_path):
    src_file = tmp_path / "s.txt"
    src_file.write_text("He walked to town and bought some bread for his mother in the morning.", encoding="utf-8")
    wd = tmp_path / "work"
    r = _run("prepare", "--input", src_file, "--workdir", wd, "--chunk-words", 100, "--era-year", 1920)
    assert r.returncode == 0
    (wd / "translations" / "chunk_001.txt").write_text("他简直 yyds，绝绝子，走进城给妈妈买了面包。", encoding="utf-8")
    rcheck = _run("check", "--workdir", wd)
    rep = json.loads((wd / "reports" / "translation_chunk_001.json").read_text(encoding="utf-8"))
    assert len(rep["era_slang"]) >= 1 or any(i["check"] == "时代语域错位" for i in rep["issues"])
    assert not rep["all_passed"]
