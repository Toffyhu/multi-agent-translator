"""离线测试：Agent 去留审计的解析、补丁与过度编辑指标算法（不调用任何 LLM）。"""
from benchmarks.agent_value_audit import (
    parse_full_review,
    parse_patch_lines,
    apply_quote_patches,
    compute_metrics,
    inject_errors,
)


def test_parse_full_review_delimiter():
    raw = "===问题清单===\n- “他不会走” | 否定漏译\n===修订译文===\n译文：他走了。\n"
    out = parse_full_review(raw, ref_len=4)
    assert out is not None
    assert out["revised"] == "他走了。"
    assert out["issues"][0]["quote"] == "他不会走"
    # 截断文本（无分隔符）判不合格
    assert parse_full_review("===问题清单===\n- 他", ref_len=10) is None


def test_parse_patch_lines_rejects_hallucinated_quote():
    src = "他慢慢地走到窗边，没有说话。"
    text = "- 没有说话 => 开口说话了\n- 根本不存在的句子 => 替换\n- 模板示例原片段 => xxx\n"
    out = parse_patch_lines(text, src)
    assert len(out) == 1
    assert out[0]["quote"] == "没有说话"


def test_apply_quote_patches_only_touches_target():
    src = "春天的雨很凉，他没有出门。他站在窗前发呆。"
    issues = [{"quote": "没有出门", "fix": "出了门"}]
    rev, info = apply_quote_patches(src, issues)
    assert rev == "春天的雨很凉，他出了门。他站在窗前发呆。"
    assert info["applied_patches"] == 1 and info["unapplied_patches"] == 0


def test_over_edit_ratio_zero_for_exact_local_patch():
    src = "第一句完整无误。第二句他也不会去。第三句也很正常。"
    # 注入区间假定为“也不会”所在的“也不”位置
    start = src.index("也不")
    injected = [{"kind": "negation_flip", "start": start, "end": start + 2, "orig_text": "也不", "bad_text": src[start:start+2]}]
    # 仅修注入片段，未动其他任何字 -> 过度编辑率必须为 0，且检出率为 1
    issues = [{"quote": src[start:start + 2], "fix": "都"}]
    rev, _ = apply_quote_patches(src, issues)
    m = compute_metrics(src, issues, rev, injected)
    assert m["recall"] == 1.0
    assert m["over_edit_ratio"] == 0.0
    assert m["injected_edit_ratio"] > 0

    # 若全篇自由润色改动了第一句，过度编辑率 > 0
    rev_free = "首句相当完整无误。" + rev.split("。", 1)[1]
    m2 = compute_metrics(src, issues, rev_free, injected)
    assert m2["over_edit_ratio"] > 0


def test_inject_errors_always_three_disjoint():
    text = (
        "这是一个安静的下午，阳光透过窗户。他不会忘记这里。二十英里外有座山。"
        "树叶在风中慢慢落下。她没有说话。远处的钟声响起。他在等一个朋友。"
    )
    corrupt, inj = inject_errors(text, "u1", ["negation_flip", "phrase_omission", "register_anachronism"])
    assert len(inj) == 3
    for i, it in enumerate(inj):
        assert it["end"] > it["start"]
        assert corrupt[it["start"]:it["end"]] == it["bad_text"]
        if i > 0:
            assert inj[i - 1]["end"] <= it["start"]
