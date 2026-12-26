#!/usr/bin/env python3
"""P0框架优化测试：段落级质量门槛 + N版融合 + 流水线接线

测试策略（沿用项目错误注入文化）：
1. 确定性检查：好译文放行，注入已知错误必须检出
2. 重试循环：mock refusion_fn 返回修正版，验证修复计数
3. N版融合：mock LLM 捕获提示词，验证N版规则生成+向后兼容
4. 接线验证：PipelineStage.QUALITY_GATE 存在且编排正确
"""
import sys
import os
import tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.quality_gate import SegmentQualityGate, format_issues_for_retry

PASS = FAIL = 0
def check(name: str, cond: bool, detail: str = ""):
    global PASS, FAIL
    if cond:
        PASS += 1; print(f"  ✅ {name}")
    else:
        FAIL += 1; print(f"  ❌ {name} {detail}")

# ═══════════════════════════════════════════
# 测试1：好译文应放行
# ═══════════════════════════════════════════

def _run_checks() -> bool:
    global PASS, FAIL
    PASS = FAIL = 0
    print("\n━━━ 测试1：干净译文放行 ━━━")

    SRC = ("The old man walked slowly down the dusty road, his boots kicking up small "
           "clouds of red dirt. He had been walking since dawn, and the sun was now high "
           "overhead, beating down on his weathered hat. In his pocket he carried 47 dollars "
           "and a letter from his daughter, folded twice and soft at the edges.")
    GOOD = ("老人沿着尘土飞扬的道路慢慢走着，靴子踢起一小团一小团红色的尘土。"
            "他从黎明起就在赶路，此刻烈日当空，炙烤着他那顶饱经风霜的帽子。"
            "口袋里装着47美元和女儿的一封信，信叠了两折，边缘已经软了。")

    gate = SegmentQualityGate(terminology={"daughter": "女儿"}, threshold=0.75)
    scores = gate.evaluate(SRC, GOOD)
    check("干净译文通过门槛", all(s.passed for s in scores),
          f"score={[round(s.score,2) for s in scores]}")
    check("干净译文零问题", all(len(s.issues) == 0 for s in scores),
          f"issues={[i.check for s in scores for i in s.issues]}")

    # ═══════════════════════════════════════════
    # 测试2：错误注入 — 漏译/数字丢失
    # ═══════════════════════════════════════════
    print("\n━━━ 测试2：错误注入·漏译+数字丢失 ━━━")

    BAD_OMIT = "老人沿着道路走着。他从黎明就在赶路，太阳很高。口袋里装着钱和一封信。"
    scores = gate.evaluate(SRC, BAD_OMIT)
    all_issues = [i for s in scores for i in s.issues]
    checks_found = {i.check for i in all_issues}
    check("检出: 不通过", not scores[0].passed, f"score={scores[0].score:.2f}")
    check("检出: 长度比异常(漏译迹象)", "长度比异常" in checks_found)
    check("检出: 数字丢失(47美元)", "数字丢失" in checks_found,
          f"实际检出={checks_found}")

    # ═══════════════════════════════════════════
    # 测试3：错误注入 — 翻译腔模式
    # ═══════════════════════════════════════════
    print("\n━━━ 测试3：错误注入·翻译腔 ━━━")

    BAD_TESE = ("这位老人通过缓慢的方式沿着充满尘土的道路行走，他的靴子正在进行踢起"
                "红色尘土的操作。他从黎明起就在赶路，太阳进行了高挂在天上。"
                "他做出了带着47美元和一封信的决定，信是叠了两折的，边缘是软了的。")
    scores = gate.evaluate(SRC, BAD_TESE)
    all_issues = [i for s in scores for i in s.issues]
    checks_found = {i.check for i in all_issues}
    details = " ".join(i.detail for i in all_issues)
    check("检出: 翻译腔(多项)", "翻译腔" in checks_found)
    check("检出: 通过…的方式", "方式从句" in details, details)
    check("检出: 进行了…操作(名词化)", "名词化赘余" in details, details)
    check("检出: 做出了…决定", "做出决定" in details, details)
    check("检出: 的字堆叠", "的字堆叠" in details, details)

    # ═══════════════════════════════════════════
    # 测试4：错误注入 — 术语漂移 + 空译文
    # ═══════════════════════════════════════════
    print("\n━━━ 测试4：错误注入·术语漂移+空段 ━━━")

    BAD_TERM = ("老人沿着尘土飞扬的道路慢慢走着，靴子踢起红色的尘土。他从黎明起就在赶路，"
                "烈日当空。口袋里装着47美元和那个女人的一封信，信叠了两折，边缘软了。")
    scores = gate.evaluate(SRC, BAD_TERM)
    checks_found = {i.check for s in scores for i in s.issues}
    check("检出: 术语漂移(daughter→女儿)", "术语漂移" in checks_found, f"实际={checks_found}")

    scores = gate.evaluate(SRC, "")
    check("检出: 空译文(critical)", not scores[0].passed and
          any(i.severity == "critical" for s in scores for i in s.issues))

    # ═══════════════════════════════════════════
    # 测试5：重试循环 — mock refusion_fn 修复
    # ═══════════════════════════════════════════
    print("\n━━━ 测试5：重试循环·诊断书驱动修复 ━━━")

    call_log = []
    def mock_refusion(source_seg, bad_target, issues):
        """模拟：收到问题清单 → 返回修正版"""
        call_log.append([i.check for i in issues])
        return GOOD  # 修正版就是干净译文

    result = gate.run(SRC, BAD_OMIT, refusion_fn=mock_refusion)
    check("重试被触发(诊断书传递)", len(call_log) >= 1, f"calls={call_log}")
    check("诊断书包含问题项", any(len(c) > 0 for c in call_log))
    check("修复计数=1", result.fixed_segments == 1, f"fixed={result.fixed_segments}")
    check("遗留失败=0", result.remaining_failures == 0, f"remaining={result.remaining_failures}")
    check("终轮通过率100%", result.final_pass_rate == 1.0)
    check("首轮通过率<100%", result.initial_pass_rate < 1.0)
    check("摘要可读", "质量门槛" in result.summary())

    # 不传 refusion_fn → 纯诊断模式
    result_diag = gate.run(SRC, BAD_OMIT)
    check("诊断模式: 零轮次", result_diag.rounds_used == 0)
    check("诊断模式: 仍报告失败段", result_diag.failed_segments == 1)

    # ═══════════════════════════════════════════
    # 测试6：多段对齐 + 段落错位警告
    # ═══════════════════════════════════════════
    print("\n━━━ 测试6：多段落处理 ━━━")

    SRC_MULTI = SRC + "\n\n" + SRC
    GOOD_MULTI = GOOD + "\n\n" + GOOD
    result = gate.run(SRC_MULTI, GOOD_MULTI)
    check("两段全通过", result.total_segments == 2 and result.all_passed)

    result = gate.run(SRC_MULTI, GOOD)  # 译文只有1段，源2段
    check("段落错位有警告", any("段落数不一致" in w for w in result.chapter_issues),
          f"issues={result.chapter_issues}")

    # ═══════════════════════════════════════════
    # 测试7：N版融合提示词（mock LLM 捕获）
    # ═══════════════════════════════════════════
    print("\n━━━ 测试7：N版融合·向后兼容 ━━━")

    from src.models.registry import ModelRegistry
    from src.assets.schema import AssetStore
    from src.agents.chief_editor import ChiefEditorAgent

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    registry = ModelRegistry(os.path.join(repo_root, 'config', 'models.yaml'))
    assets = AssetStore(tempfile.mkdtemp(prefix='tg_test_assets_'))
    editor = ChiefEditorAgent(registry, assets, mode='literary')

    captured = {}
    def mock_llm(**kwargs):
        captured.update(kwargs)
        return "【融合结果】", None
    editor._call_llm = mock_llm

    # 7a: N版模式（3版）
    r = editor.fusion_mode(
        chapter_id=1, chapter_title="Test",
        versions=[
            {"name": "A", "label": "直译", "text": "直译版内容"},
            {"name": "B", "label": "再创", "text": "再创版内容"},
            {"name": "C", "label": "青年版", "text": "青年版内容"},
        ],
    )
    prompt3 = captured.get("user_prompt", "")
    check("N版: 版本计数=3", r.data.get("version_count") == 3)
    # 无源文时默认走旧混合兼容规则；源文锚定 sentence_mix 与显式 paragraph_coherent 单独验证
    check("N版: 三版内容均在场", all(t in prompt3 for t in ["直译版内容", "再创版内容", "青年版内容"]))

    editor.fusion_mode(
        chapter_id=1, chapter_title="Test",
        source_text="English source sentence for coherence test.", voice_contract="声音契约",
        versions=[
            {"name": "A", "label": "直译", "text": "直译版内容"},
            {"name": "B", "label": "再创", "text": "再创版内容"},
            {"name": "C", "label": "青年版", "text": "青年版内容"},
        ],
        strategy="paragraph_coherent",
    )
    prompt_coh = captured.get("user_prompt", "")
    check("N版(显式连贯策略): 段落连贯策略规则", "连贯优先于单句惊艳" in prompt_coh)

    # 7a-legacy: 显式旧策略仍可用
    editor.fusion_mode(
        chapter_id=1, chapter_title="Test",
        versions=[{"name":"A","label":"直译","text":"直译版内容"},
                  {"name":"B","label":"再创","text":"再创版内容"},
                  {"name":"C","label":"青年版","text":"青年版内容"}],
        strategy="sentence_mix",
    )
    prompt3_legacy = captured.get("user_prompt", "")
    check("N版(旧策略): 含逐句择优规则", "逐句择优" in prompt3_legacy and "以直译版为基准" in prompt3_legacy)

    # 7b: 向后兼容（旧两版签名，默认新策略 + 显式旧策略）
    r = editor.fusion_mode(chapter_id=1, chapter_title="Test",
                           v1_direct="直译版内容", v2_rewrite="再创版内容")
    prompt2 = captured.get("user_prompt", "")
    check("兼容: 版本计数=2", r.data.get("version_count") == 2)
    check("兼容: 提示词含2个版本", "2 个版本" in prompt2 or "2个版本" in prompt2)
    check("兼容: 含版本A/版本B", "版本A" in prompt2 and "版本B" in prompt2)

    editor.fusion_mode(chapter_id=1, chapter_title="Test",
                       v1_direct="直译版内容", v2_rewrite="再创版内容", strategy="sentence_mix")
    prompt2_legacy = captured.get("user_prompt", "")
    check("兼容(旧策略): 用旧融合规则(非逐句择优)", "以A（直译）为准" in prompt2_legacy and "逐句择优" not in prompt2_legacy)

    # ═══════════════════════════════════════════
    # 测试8：流水线接线
    # ═══════════════════════════════════════════
    print("\n━━━ 测试8：流水线接线 ━━━")

    from src.pipeline.orchestrator import PipelineStage, TranslationPipeline
    check("QUALITY_GATE 阶段已定义", PipelineStage.QUALITY_GATE.value == "quality_gate")
    check("_run_quality_gate 方法存在", hasattr(TranslationPipeline, "_run_quality_gate"))
    import inspect
    src_run = inspect.getsource(TranslationPipeline.run)
    check("run() 中阶段1.9已编排", "阶段1.9" in src_run and "QUALITY_GATE" in src_run)

    # ═══════════════════════════════════════════
    print(f"\n{'═'*40}")
    print(f"测试结果: ✅ {PASS} 通过 / ❌ {FAIL} 失败")
    print('═'*40)
    return FAIL == 0


def test_all_checks():
    assert _run_checks(), f"{FAIL} 项断言失败"


if __name__ == "__main__":
    sys.exit(0 if _run_checks() else 1)
