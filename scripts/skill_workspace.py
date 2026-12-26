#!/usr/bin/env python3
"""Agent Skill 零 API 工作台（纯 Python 标准库 + src/utils 确定性工具）

配合仓库根目录 SKILL.md 使用：宿主 Agent 负责翻译/再创本身，本脚本负责
确定性切块、作者声音契约、时代语域与翻译腔质量门槛、零丢失合并。

子命令:
    prepare  切块并生成声音契约与给宿主 Agent 的任务书
    check    对已产出的译文运行确定性质量门槛与时代语域检测
    merge    校验无漏块后按序零丢失合并译文并生成报告
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _load_utils():
    # src/__init__.py 已为惰性加载，不会拉起 agent_core
    from src.utils.quality_gate import SegmentQualityGate
    from src.utils.voice_profile import build_voice_contract, detect_era_slang, compute_voice_profile
    from src.utils.text_blocks import split_paragraphs
    return SegmentQualityGate, build_voice_contract, detect_era_slang, compute_voice_profile, split_paragraphs


def make_chunks(source_text: str, chunk_words: int = 700) -> list[str]:
    """按自然段聚合成块，绝不跨块丢字；单段超阈值时保留完整段落（不腰斩句子）。"""
    _, _, _, _, split_paragraphs = _load_utils()
    paras = split_paragraphs(source_text)
    chunks: list[str] = []
    cur: list[str] = []
    words = 0
    for p in paras:
        w = len(p.split())
        if cur and words + w > chunk_words:
            chunks.append("\n\n".join(cur))
            cur, words = [], 0
        cur.append(p)
        words += w
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks


def write_task_brief(workdir: Path, manifest: dict, contract: str) -> None:
    chunk_lines = "\n".join(
        f"- `{c['id']}`：源文 `{c['source_file']}`（{c['words']} 词）→ 输出 `translations/{c['id']}.txt`"
        for c in manifest["chunks"]
    )
    brief = f"""# 文学翻译任务书（宿主 Agent 执行版 · 零 API Key）

你（宿主 Agent）扮演译者 + 再创作者 + 主编三重角色，为下方分块生成出版级中文译文。
本工作流用确定性脚本守住底线，用宿主 Agent 的语义能力完成文学再创。

## 一、全书作者声音契约（每块都必须遵守）
{contract}

## 二、通用硬规则
1. **零漏译**：逐句对应英文原文信息点，不合并情节、不用概括代替细节；所有数字、年份、度量保留。
2. **零截断**：完整翻译该块全文，不在中途总结或省略。按原文空行保留段落划分。
3. **作者声音优先**：贴合上方句长节奏与语域契约。可以为了自然中文重组句序，但不得把沉郁写实改成网文爽感或俏皮段子。
4. **时代语域红线**：除非原文本身就是当代网络文本，禁用“绝绝子、yyds、破防、内卷、躺平、emo、人设、吐槽、硬核、出圈”等当代网络流行语。
5. **禁止元话语**：不输出“译者注”“注：”“译文如下”等说明，不保留英文括号解释（人名首次出现可括号注原文）。直接输出中文正文。
6. **写入位置**：把每块译文写入下方指定路径（UTF-8）。不要改动 `chunks/` 下的源文文件。

## 三、分块清单
{chunk_lines}

## 四、执行闭环
1. 翻译全部块并写入 `translations/<chunk_id>.txt`。
2. 运行检查：`python {ROOT / 'scripts' / 'skill_workspace.py'} check --workdir "{workdir}"`
3. 对未通过门槛的块：读取 `reports/translation_<chunk_id>.json` 中具体问题清单，**带着诊断书修订该块**（最多 2 轮，避免过度改写损害声音）。然后再运行一次 check。
4. 若某块有“质量门槛过重/误伤但原文无误”的修改版，可写入 `finals/<chunk_id>.txt` 作为人工定稿（merge 优先采用 finals/）。
5. 合并：`python {ROOT / 'scripts' / 'skill_workspace.py'} merge --workdir "{workdir}" --output "{workdir / 'final_translation.md'}"`
"""
    (workdir / "TASK_FOR_AGENT.md").write_text(brief, encoding="utf-8")


def cmd_prepare(args: argparse.Namespace) -> int:
    _, build_voice_contract, _, compute_voice_profile, _ = _load_utils()
    in_path = Path(args.input).expanduser().resolve()
    if not in_path.exists():
        print(f"[错误] 输入文件不存在: {in_path}", file=sys.stderr)
        return 2
    text = in_path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        print(f"[错误] 输入文件为空: {in_path}", file=sys.stderr)
        return 2

    workdir = Path(args.workdir).expanduser().resolve()
    for sub in ("chunks", "translations", "finals", "reports"):
        (workdir / sub).mkdir(parents=True, exist_ok=True)

    chunks = make_chunks(text, chunk_words=args.chunk_words)
    # 零丢失自检：所有自然段拼接后非空词元与原文一致
    src_words = text.split()
    chunk_words_all = " ".join(chunks).split()
    if len(src_words) != len(chunk_words_all):
        print(f"[错误] 分块词数不守恒 ({len(src_words)} vs {len(chunk_words_all)})", file=sys.stderr)
        return 1

    meta = []
    for i, c in enumerate(chunks, 1):
        cid = f"chunk_{i:03d}"
        rel = f"chunks/{cid}.txt"
        (workdir / rel).write_text(c, encoding="utf-8")
        meta.append({
            "id": cid, "source_file": rel, "words": len(c.split()), "chars": len(c),
            "sha256": hashlib.sha256(c.encode("utf-8")).hexdigest(),
        })

    profile = compute_voice_profile(text)
    _, contract = build_voice_contract(
        text, target_style=args.style, author=args.author, era_year=args.era_year,
    )
    manifest = {
        "version": "0.3.0",
        "source_path": str(in_path),
        "title": args.title or in_path.stem,
        "author": args.author,
        "era_year": args.era_year,
        "chunk_words_target": args.chunk_words,
        "total_words": len(src_words),
        "chunk_count": len(chunks),
        "voice_profile": asdict(profile) if hasattr(profile, "__dataclass_fields__") else vars(profile),
        "voice_contract": contract,
        "chunks": meta,
    }
    (workdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    write_task_brief(workdir, manifest, contract)
    print(f"已创建 Skill 工作区: {workdir}")
    print(f"共 {len(chunks)} 块，合计 {len(src_words)} 词（词数守恒校验通过）")
    print(f"下一步：请宿主 Agent 阅读 {workdir / 'TASK_FOR_AGENT.md'} 并逐块产出译文。")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    SegmentQualityGate, _, detect_era_slang, _, _ = _load_utils()
    workdir = Path(args.workdir).expanduser().resolve()
    mpath = workdir / "manifest.json"
    if not mpath.exists():
        print(f"[错误] 找不到 manifest.json，请先运行 prepare: {workdir}", file=sys.stderr)
        return 2
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    stage = args.stage
    out_dir = workdir / ("finals" if stage == "final" else "translations")

    gate = SegmentQualityGate(threshold=args.threshold, era_guard=True)
    done, passed_chunks = 0, 0
    for c in manifest["chunks"]:
        tpath = out_dir / f"{c['id']}.txt"
        if not tpath.exists():
            continue
        src = (workdir / c["source_file"]).read_text(encoding="utf-8")
        tgt = tpath.read_text(encoding="utf-8").strip()
        scores = gate.evaluate(src, tgt)
        n = max(1, len(scores))
        all_pass = all(s.passed for s in scores) and bool(tgt)
        done += 1
        passed_chunks += int(all_pass)
        issues = [
            {"segment": s.index, "check": iss.check, "severity": iss.severity, "detail": iss.detail, "snippet": s.target[:60]}
            for s in scores for iss in s.issues
        ]
        report = {
            "chunk_id": c["id"], "all_passed": all_pass,
            "pass_rate": round(sum(1 for s in scores if s.passed) / n, 3),
            "mean_score": round(sum(s.score for s in scores) / n, 4),
            "era_slang": detect_era_slang(tgt),
            "issues": issues,
        }
        (workdir / "reports" / f"{stage}_{c['id']}.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        flag = "PASS" if all_pass else "FIX "
        print(f"[{flag}] {c['id']} | 段通过率 {report['pass_rate']:.0%} | 均分 {report['mean_score']:.3f} | 问题 {len(issues)} | 网络梗 {len(report['era_slang'])}")

    total = len(manifest["chunks"])
    print(f"\n已检查 {done}/{total} 块；整章一次通过 {passed_chunks} 块（详细问题见 {workdir / 'reports'}）")
    if done < total:
        print(f"注意：仍有 {total - done} 块未产出译文。")
    return 0 if done == total and passed_chunks == total else 1


def cmd_merge(args: argparse.Namespace) -> int:
    SegmentQualityGate, _, detect_era_slang, _, _ = _load_utils()
    workdir = Path(args.workdir).expanduser().resolve()
    manifest = json.loads((workdir / "manifest.json").read_text(encoding="utf-8"))
    gate = SegmentQualityGate(threshold=args.threshold, era_guard=True)

    chosen_texts, sources, used_finals, missing = [], [], [], []
    for c in manifest["chunks"]:
        fpath = workdir / "finals" / f"{c['id']}.txt"
        tpath = workdir / "translations" / f"{c['id']}.txt"
        use = fpath if (not args.strict_translation and fpath.exists() and fpath.read_text(encoding="utf-8").strip()) else tpath
        if not use.exists() or not use.read_text(encoding="utf-8").strip():
            missing.append(c["id"])
            continue
        txt = use.read_text(encoding="utf-8").strip()
        # 去除模型偶发输出的“译文如下”首行
        txt = re.sub(r"^(?:以下是译文|译文如下|翻译如下)[:：]?\s*\n", "", txt)
        chosen_texts.append(txt)
        sources.append((workdir / c["source_file"]).read_text(encoding="utf-8").strip())
        used_finals.append((c["id"], use.parent.name))

    if missing:
        print(f"[错误] 拒绝合并：以下 {len(missing)} 个分块尚无译文，存在漏译风险：{', '.join(missing)}", file=sys.stderr)
        return 2

    merged = "\n\n".join(chosen_texts)
    full_src = "\n\n".join(sources)
    scores = gate.evaluate(full_src, merged)
    slang = detect_era_slang(merged)
    n = max(1, len(scores))
    report = {
        "title": manifest["title"], "author": manifest["author"],
        "chunks_total": len(manifest["chunks"]), "chunks_missing": 0,
        "used_finals_overrides": sum(1 for _, d in used_finals if d == "finals"),
        "source_words": len(full_src.split()), "target_chars": len(merged),
        "char_ratio": round(len(re.sub(r"\s", "", merged)) / max(1, len(re.sub(r"\s", "", full_src))), 3),
        "gate_pass_rate": round(sum(1 for s in scores if s.passed) / n, 3),
        "gate_mean_score": round(sum(s.score for s in scores) / n, 4),
        "era_slang_hits": slang,
    }
    out_path = Path(args.output).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = f"# {manifest['title']}\n\n" + (f"**作者**: {manifest['author']}\n\n" if manifest["author"] else "") + "---\n\n"
    out_path.write_text(header + merged + "\n", encoding="utf-8")
    (workdir / "merge_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"零丢失合并完成（{report['chunks_total']}/{report['chunks_total']} 块齐全）→ {out_path}")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Agent Skill 文学翻译零 API 工作台")
    sub = p.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("prepare", help="切块并生成声音契约与任务书")
    pp.add_argument("--input", required=True)
    pp.add_argument("--workdir", required=True)
    pp.add_argument("--chunk-words", type=int, default=700)
    pp.add_argument("--style", default="")
    pp.add_argument("--author", default="")
    pp.add_argument("--title", default="")
    pp.add_argument("--era-year", type=int, default=None)
    pp.set_defaults(func=cmd_prepare)

    pc = sub.add_parser("check", help="对已产出译文做确定性质量门槛检查")
    pc.add_argument("--workdir", required=True)
    pc.add_argument("--stage", default="translation", choices=["translation", "final"])
    pc.add_argument("--threshold", type=float, default=0.75)
    pc.set_defaults(func=cmd_check)

    pm = sub.add_parser("merge", help="零丢失合并（有缺块则拒绝）")
    pm.add_argument("--workdir", required=True)
    pm.add_argument("--output", required=True)
    pm.add_argument("--threshold", type=float, default=0.75)
    pm.add_argument("--strict-translation", action="store_true", help="忽略 finals/ 覆盖稿，只用 translations/")
    pm.set_defaults(func=cmd_merge)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
