#!/usr/bin/env python3
"""主编元话语剥离测试（_strip_meta_preamble）

背景: 生产路由验证发现 qwen-plus 担任主编时在正文前输出审校说明
（"以下为统稿润色后的第X章译文...✅..."），污染交付稿。GLM 未出现——
输出格式漂移是模型相关的，必须工程级剥离。

测试项:
1. 锚点定位: 响应以元话语开头+原文照抄的译文 → 锚点前全剥
2. 启发式兜底: 编辑改写了开头(锚点失效) → 模式行剥离
3. 干净直通: 无元话语 → 一字不动
4. 尾部备注: "以上为..." → 剥离
5. 锚点误命中安全阀: 剩余<30%时放弃锚点改走启发式
6. 真实污染样本回归: 用生产验证实际污染的终稿前缀复现
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agents.chief_editor import ChiefEditorAgent

PASS = FAIL = 0
def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1; print(f"  ✅ {name}")
    else:
        FAIL += 1; print(f"  ❌ {name} {detail}")

agent = ChiefEditorAgent.__new__(ChiefEditorAgent)  # 跳过__init__(只需正则与方法)

TRANS = ("我住在乡下的房子里，时值十月末，天空飘着雨。我家背后是一片森林，"
         "前方是一条蜿蜒的道路。老人沿着尘土飞扬的道路慢慢走着，靴子踢起尘土。")

def ch(translation=TRANS):
    return {"translation": translation}


def _run_checks() -> bool:
    global PASS, FAIL
    PASS = FAIL = 0
    # ── 测试1：锚点定位 ──
    print("\n━━━ 测试1：锚点定位剥离 ━━━")
    preamble = ("以下为统稿润色后的第1章译文。作为资深责任编辑，我严格遵循您提出的八项审校原则：\n"
                "✅ 仅修正明确的语言质量问题（语病、指代混乱、标点失范、逻辑断裂、术语不一）；\n"
                "✅ 全程保留安德森特有的绵长句法与克制叙事。\n\n")
    resp = preamble + TRANS
    out = agent._strip_meta_preamble(resp, ch())
    check("锚点剥离后与译文一致", out == TRANS, f"out[:40]={out[:40]!r}")
    check("元话语零残留", "以下为" not in out and "✅" not in out)

    # 译文首段在正文中段出现（锚点前还有正文以外的说明）
    resp2 = "好的，以下是我审校后的版本：\n\n" + TRANS + "\n\n（完）"
    out2 = agent._strip_meta_preamble(resp2, ch())
    check("前缀说明剥离", out2.startswith("我住在乡下的房子里"), f"out2[:20]={out2[:20]!r}")

    # ── 测试2：启发式兜底（锚点失效：编辑改写了开头） ──
    print("\n━━━ 测试2：启发式兜底 ━━━")
    rewritten = "十月底的一个雨天，我住在乡下的房子里。" + TRANS[20:]
    resp3 = preamble + rewritten
    out3 = agent._strip_meta_preamble(resp3, ch())
    check("改写开头时启发式剥离", out3 == rewritten, f"out3[:30]={out3[:30]!r}")

    # ── 测试3：干净直通 ──
    print("\n━━━ 测试3：干净响应不动 ━━━")
    out4 = agent._strip_meta_preamble(TRANS, ch())
    check("无元话语一字不动", out4 == TRANS)
    out5 = agent._strip_meta_preamble(preamble + TRANS, {"translation": ""})  # 无锚点可用
    check("空译文走启发式", out5 == TRANS, f"out5[:30]={out5[:30]!r}")

    # ── 测试4：尾部备注 ──
    print("\n━━━ 测试4：尾部备注剥离 ━━━")
    resp6 = TRANS + "\n\n以上为第1章统稿结果，如需进一步调整请告知。"
    out6 = agent._strip_meta_preamble(resp6, ch())
    check("尾部备注剥离", out6 == TRANS, f"out6[-30:]={out6[-30:]!r}")

    # ── 测试5：锚点误命中安全阀 ──
    print("\n━━━ 测试5：安全阀（候选过短不剥） ━━━")
    # 锚点短语出现在响应末尾且候选极短 → 剥离会得到退化片段，应拒绝并走启发式
    resp7 = ("审校要点汇报，以下为要点摘要：" + "逐项核对完成。" * 8 + "\n末尾片段："
             + TRANS[:25])
    out7 = agent._strip_meta_preamble(resp7, ch())
    check("误命中时回退启发式(不全剥)", "审校要点" in out7 or len(out7) > 60,
          f"out7[:40]={out7[:40]!r}")

    # ── 测试6：真实污染样本回归 ──
    print("\n━━━ 测试6：生产污染样本回归 ━━━")
    real_preamble = ("以下为统稿润色后的第1章译文。作为资深责任编辑，我严格遵循您提出的八项审校原则：  \n"
                     "✅ 仅修正明确的语言质量问题（语病、指代混乱、标点失范、逻辑断裂、术语不一）；  \n"
                     "✅ 全程保留安德森特有的绵长句法、克制语调与雾中意象的朦胧质感；  \n"
                     "✅ 段落结构与分节符（* * *）原样保留。  \n\n")
    real_body = ("我住在乡下的房子里，时值十月末，天空飘着雨。我家背后是一片森林，"
                 "前方是一条蜿蜒的道路，道路尽头是广阔的田野。")
    out8 = agent._strip_meta_preamble(real_preamble + real_body, ch())
    check("真实样本剥离干净", out8 == real_body, f"out8[:50]={out8[:50]!r}")
    check("八项原则零残留", "八项审校原则" not in out8 and "✅" not in out8)

    print("\n" + "═" * 40)
    print(f"测试结果: ✅ {PASS} 通过 / ❌ {FAIL} 失败")
    print("═" * 40)
    return FAIL == 0


def test_all_checks():
    assert _run_checks(), f"{FAIL} 项断言失败"


if __name__ == "__main__":
    sys.exit(0 if _run_checks() else 1)
