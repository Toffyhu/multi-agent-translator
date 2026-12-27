#!/usr/bin/env python3
"""多智能体文学翻译启动器 — 统一调用 TranslationPipeline 主链路

用法:
    # 内置公版语料（开箱即用，无需下载额外选本）
    export ZHIPU_API_KEY='你的智谱Key'   # 智谱 glm-4-flash / glm-4.7-flash 当前提供免费公共额度
    python run_translation.py --story brothers --models-config config/models_free_glm.yaml

    # 翻译自己的英文文件（.txt / .md）
    python run_translation.py --file path/to/story.txt --title "My Story" --author "A. Author" \
        --models-config config/models_free_glm.yaml --output ./output
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import yaml

EXAMPLES_DIR = ROOT / "examples"


def load_dotenv(path: Path | None = None) -> None:
    """轻量读取 .env（不覆盖已存在的环境变量，无需 python-dotenv 依赖）。"""
    env_path = path or (ROOT / ".env")
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def load_manifest() -> dict:
    mpath = EXAMPLES_DIR / "manifest.json"
    return json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}


def resolve_story_key(name: str) -> str:
    """大小写不敏感解析故事名，兼容 'brothers[2]'、'BROTHERS' 及别名。"""
    raw = (name or "").strip().lower()
    norm = re.sub(r"[\s\-]+", "_", raw)
    manifest = load_manifest()
    for key, info in manifest.items():
        candidates = {key.lower(), info.get("title", "").lower()}
        candidates |= {a.lower() for a in info.get("aliases", [])}
        norm_candidates = {re.sub(r"[\s\-]+", "_", c) for c in candidates}
        base = re.sub(r"\s*\[\d+\]$", "", raw)
        if raw in candidates or norm in norm_candidates or base == key:
            return key
    raise KeyError(f"未知故事名: {name!r}。可选内置故事: {', '.join(manifest.keys())}（或用 --file 指定任意英文文件）")


def load_story(story_name: str, max_words: int = 0) -> dict:
    key = resolve_story_key(story_name)
    info = load_manifest()[key]
    fpath = EXAMPLES_DIR / info["file"]
    text = fpath.read_text(encoding="utf-8").strip()
    if max_words and max_words > 0:
        text = " ".join(text.split()[:max_words])
    return {"key": key, "text": text, "title": info["title"], "author": info["author"], "era_year": info.get("era_year")}


def load_file_text(file_path: str, max_words: int = 0) -> str:
    p = Path(file_path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"源文件不存在: {p}")
    text = p.read_text(encoding="utf-8", errors="replace").strip()
    if max_words and max_words > 0:
        text = " ".join(text.split()[:max_words])
    if not text:
        raise ValueError(f"文件为空: {p}")
    return text


def check_primary_api_key(models_config_path: str) -> tuple[bool, str]:
    """检查主映射涉及的 provider 是否至少有一个配置了 API Key（fallback 可在跨 provider 间切换）。"""
    cfg = yaml.safe_load(Path(models_config_path).read_text(encoding="utf-8")) or {}
    providers = cfg.get("providers", {})
    mapping = cfg.get("agent_model_mapping", {})
    needed_providers = set()
    for m in mapping.values():
        if not isinstance(m, dict):
            continue
        for k, v in m.items():
            if k == "rationale" or not isinstance(v, str) or "/" not in v:
                continue
            if k == "primary" or k == "default" or k.endswith("_fallback") or k == "fallback" or k == "literary":
                needed_providers.add(v.split("/", 1)[0])
    if not needed_providers:
        needed_providers = set(providers.keys())
    available = []
    envs = set()
    for pname in sorted(needed_providers):
        env_name = providers.get(pname, {}).get("api_key_env", "")
        if env_name:
            envs.add(env_name)
            if os.environ.get(env_name):
                available.append(env_name)
    return bool(available), ", ".join(sorted(envs))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="多智能体文学翻译流水线（V1直译+V2/V3再创+源文锚定融合+质量门槛+主编统稿）")
    src = parser.add_mutually_exclusive_group(required=False)
    src.add_argument("--story", help="内置公版故事名（大小写不敏感）：brothers / free_mans_worship")
    src.add_argument("--file", help="自定义英文源文本路径（.txt / .md）")
    parser.add_argument("--title", default="", help="作品标题（--file 时可选）")
    parser.add_argument("--author", default="", help="作者名（--file 时可选）")
    parser.add_argument("--mode", default="literary", choices=["literary", "legal", "academic"], help="流水线模式")
    parser.add_argument("--models-config", default="", help="模型配置文件路径（默认按已配置的 API Key 自动选择）")
    parser.add_argument("--config", default=str(ROOT / "config" / "default.yaml"), help="流水线阶段配置")
    parser.add_argument("--output", default="./output", help="输出目录（默认 ./output）")
    parser.add_argument("--assets-dir", default="./assets_store", help="知识资产与错题本存放目录")
    parser.add_argument("--words", type=int, default=0, help="只翻译前 N 个英文词（0=全文；调试用）")
    parser.add_argument("--no-rewrite", action="store_true", help="关闭再创与融合（仅直译+统稿）")
    parser.add_argument("--voice-guard", action="store_true", default=False, help="开启作者声音契约提示注入（默认关闭；确定性网络梗拦截始终开启）")
    parser.add_argument("--no-voice-guard", action="store_false", dest="voice_guard", help=argparse.SUPPRESS)
    parser.add_argument("--defect-memory", action="store_true", default=False, help="开启跨章错题本记忆（默认关闭，尚未证明增量）")
    parser.add_argument("--no-defect-memory", action="store_false", dest="defect_memory", help=argparse.SUPPRESS)
    parser.add_argument("--fusion-strategy", default="sentence_mix", choices=["sentence_mix", "paragraph_coherent"],
                        help="默认 sentence_mix（源文锚定+逐句择优，回测融合臂中最优）；paragraph_coherent 为连贯声音契约对照")
    parser.add_argument("--doctor", action="store_true", help="仅做模型配置体检与真实探活（不翻译），核查 Key 封禁/模型名错误")
    parser.add_argument("--no-ping", action="store_true", help="配合 --doctor：只检查环境变量是否设置，不发真实请求")
    parser.add_argument("--translator-model", default="", help="覆盖主译槽位模型（格式 provider/model）")
    parser.add_argument("--checker-model", default="", help="覆盖独立核查槽位模型（建议与主译跨厂商）")
    parser.add_argument("--editor-model", default="", help="覆盖主编修补槽位模型")
    parser.add_argument("--analyst-model", default="", help="覆盖分析/术语轻活槽位模型")
    args = parser.parse_args(argv)

    load_dotenv()

    models_cfg = args.models_config
    if not models_cfg:
        if os.environ.get("ZHIPU_API_KEY") and not os.environ.get("DASHSCOPE_API_KEY"):
            models_cfg = str(ROOT / "config" / "models_free_glm.yaml")
        else:
            models_cfg = str(ROOT / "config" / "models.yaml")
    models_cfg_path = Path(models_cfg).expanduser().resolve()
    if not models_cfg_path.exists():
        print(f"[错误] 模型配置不存在: {models_cfg_path}", file=sys.stderr)
        return 2

    slot_overrides = {
        "translator": args.translator_model,
        "checker": args.checker_model,
        "editor": args.editor_model,
        "analyst": args.analyst_model,
    }

    if args.doctor:
        from src.utils.preflight import run_doctor, format_doctor_text
        rep = run_doctor(str(models_cfg_path), overrides=slot_overrides, ping=not args.no_ping)
        print(format_doctor_text(rep))
        return 0 if rep["translator_usable"] else 1

    if not args.story and not args.file:
        print("[错误] 请指定 --story 或 --file（或使用 --doctor 做模型配置体检）", file=sys.stderr)
        return 2

    # 若传入了槽位覆盖或配置使用顶层 slots，生成展开后的有效配置文件供流水线使用
    raw_yaml = yaml.safe_load(models_cfg_path.read_text(encoding="utf-8")) or {}
    if any(slot_overrides.values()) or raw_yaml.get("slots"):
        from src.utils.preflight import load_expanded_config
        eff = load_expanded_config(str(models_cfg_path), overrides=slot_overrides)
        payload = yaml.safe_dump(eff, allow_unicode=True, sort_keys=False)
        digest = hashlib.md5((str(models_cfg_path) + payload).encode("utf-8")).hexdigest()[:10]
        eff_path = Path(tempfile.gettempdir()) / f"wb_models_effective_{digest}.yaml"
        eff_path.write_text(payload, encoding="utf-8")
        models_cfg_path = eff_path

    ok_key, env_hint = check_primary_api_key(str(models_cfg_path))
    if not ok_key:
        print(f"[错误] 未检测到模型配置所需的 API Key 环境变量（任一即可）：{env_hint}", file=sys.stderr)
        print("  免费方案：export ZHIPU_API_KEY='你的智谱Key' 后加 --models-config config/models_free_glm.yaml", file=sys.stderr)
        return 2

    try:
        if args.story:
            st = load_story(args.story, max_words=args.words)
            text, title, author, era_year = st["text"], st["title"], st["author"], st["era_year"]
        else:
            text = load_file_text(args.file, max_words=args.words)
            title = args.title or Path(args.file).stem
            author = args.author or "Unknown"
            era_year = None
    except Exception as e:
        print(f"[错误] {e}", file=sys.stderr)
        return 2

    from src.agents.base import PipelineMode
    from src.pipeline.orchestrator import PipelineStage, TranslationPipeline

    mode = PipelineMode(args.mode)
    out_dir = Path(args.output).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 64)
    print(f"  作品: {title} | 作者: {author} | 原文: {len(text.split())} 词 / {len(text)} 字符")
    print(f"  模式: {mode.value} | 融合策略: {args.fusion_strategy} | 模型配置: {models_cfg_path.name}")
    print("=" * 64, flush=True)

    pipeline = TranslationPipeline(
        mode=mode,
        config_path=str(Path(args.config).resolve()) if Path(args.config).resolve().exists() else "config/default.yaml",
        models_config_path=str(models_cfg_path),
        assets_dir=args.assets_dir,
        voice_guard=args.voice_guard,
        defect_memory=args.defect_memory,
        fusion_strategy=args.fusion_strategy,
        era_year=era_year,
    )

    def on_stage(stage, res):
        status = "OK" if getattr(res, "success", False) else "FAIL"
        print(f"  [完成] {getattr(stage, 'value', stage)}: {status} ({getattr(res, 'duration_seconds', 0):.1f}s)", flush=True)

    result = asyncio.run(pipeline.run(
        source_text=text,
        title=title,
        author=author,
        target_style="自然、贴合作者声音的中文文学翻译",
        chapters=[{"chapter_id": 1, "title": title, "content": text}],
        require_human_approval=False,
        use_rewrite=False if args.no_rewrite else None,
        on_stage_complete=on_stage,
    ))

    edited_chapters = []
    if PipelineStage.EDITING in result.stages:
        edited_chapters = result.stages[PipelineStage.EDITING].data.get("edited_chapters", [])
    parts = [ch.get("edited") or ch.get("translation") or "" for ch in edited_chapters]
    final_md_body = "\n\n".join(p for p in parts if p.strip()).strip()
    if not final_md_body and result.final_output:
        final_md_body = result.final_output.get("final_text", "")

    safe_slug = re.sub(r"[^a-zA-Z0-9一-鿿_-]+", "_", title).strip("_") or "translation"
    md_path = out_dir / f"{safe_slug}_译文.md"
    meta_path = out_dir / f"{safe_slug}_运行元数据.json"
    md_text = f"# {title}\n\n**作者**: {author}\n\n---\n\n{final_md_body}\n"
    md_path.write_text(md_text, encoding="utf-8")
    meta_path.write_text(json.dumps({
        "title": title, "author": author, "mode": mode.value,
        "success": result.success, "summary": result.summary,
        "duration_seconds": round(result.total_duration_seconds, 2),
        "total_cost_usd": round(result.total_cost_usd, 6),
        "models_config": str(models_cfg_path),
        "source_words": len(text.split()), "target_chars": len(final_md_body),
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n译文已保存: {md_path}")
    print(f"运行摘要已保存: {meta_path}")
    return 0 if result.success and final_md_body else 1


if __name__ == "__main__":
    sys.exit(main())
