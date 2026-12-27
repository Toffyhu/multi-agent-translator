#!/usr/bin/env python3
"""Agent 去留审计实验（Agent Value Audit）

核心问题（回应项目方向调整）：
  单个大模型能力已足够强时，哪些外部补位真正解决了“单次交付做不到的事”，
  哪些审稿 Agent 只是在制造“过度编辑/文风磨平（over-editing）”？

方法（确定性真值 + 客观代码指标，主指标不依赖 LLM 裁判）：
  1. 用 STRONG 模型对 12 个英文文学段落做一次高质量直译，得到共享基线稿 base_zh（所有臂共享同一底稿）。
  2. 用代码在 base_zh 中精准植入 3 类已知真值错误（共 36 个，两两区间不相交）：
       - negation_flip       否定反转（如“不会”删“不”变“会”）
       - phrase_omission     短语漏译（删去一个修饰性短语，留下自然可读的残句）
       - register_anachronism 语域穿越（插入现代网梗短语，可被确定性正则检出）
     记录每个注入在腐蚀稿 corrupt_zh 中的精确字符区间 [s, e)。
  3. 四个审计臂（外加 A0 不审基线）：
       A1_free_full_review      同模型自由全篇审校 + 全篇重写输出
       A2_checklist_full_review 同模型带 5 类清单全篇审校 + 全篇重写输出
       A3_find_only_patch       只输出 quote→fix 错误处方（禁润色），由代码做精确局部替换
       A4_rule_plus_patch       先跑项目自带确定性网梗正则预扫，再把告警与原文交给模型只开 quote→fix 处方，代码局部替换
  4. 指标（纯代码计算）：
       - detect_recall:       被 issues.quote 覆盖到的注入点比例（检出能力）
       - over_edit_ratio:     非注入区原文字被删改的比例（对好文字的误伤/磨平程度，越低越好）
       - injected_edit_ratio: 注入区内文字被改动的比例（是否真动了病灶）
       - extra_alerts_per_seg:未命中任何已知注入的额外告警条数/段（含误报与底稿自然瑕疵，仅作参考）
  5. 补充成对双序盲审（事后参考指标）：A1（全篇自由审改）vs A3（局部补丁）在干净译文风味上的偏好。

用法：
  export ZHIPU_API_KEY='...'
  python benchmarks/agent_value_audit.py --out benchmarks/results_agent_value_audit.json
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))

from src.utils.voice_profile import detect_era_slang

STRONG_MODEL = os.environ.get("AUDIT_STRONG_MODEL", "glm-4.5-flash")
JUDGE_MODEL = os.environ.get("AUDIT_JUDGE_MODEL", "glm-4-flash")
BASE_URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"

_cache_lock = threading.Lock()
_print_lock = threading.Lock()


def log(msg: str) -> None:
    with _print_lock:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_json_obj(text: str) -> dict | None:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S)
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start : i + 1])
                        return obj if isinstance(obj, dict) else None
                    except Exception:
                        return None
    return None


def chat_raw(model: str, system: str, user: str, max_tokens: int, temperature: float,
             cache_dir: Path, tag: str, validator=None, retries: int = 10) -> str:
    """调用 OpenAI 兼容接口并缓存纯文本响应（带校验器与断点续跑）。"""
    api_key = os.environ.get("ZHIPU_API_KEY", "")
    if not api_key:
        raise RuntimeError("环境变量 ZHIPU_API_KEY 未设置")
    key = hashlib.md5(json.dumps([model, system, user, max_tokens, temperature], ensure_ascii=False).encode()).hexdigest()
    cfile = cache_dir / f"{tag}_{key}.txt"
    if cfile.exists():
        txt = cfile.read_text(encoding="utf-8")
        if validator is None or validator(txt):
            return txt

    body = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if model.startswith("glm-4.5") or model.startswith("glm-4.7"):
        body["thinking"] = {"type": "disabled"}

    last_err = ""
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                BASE_URL,
                data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choice = data["choices"][0]
            content = (choice["message"].get("content") or "").strip()
            if choice.get("finish_reason") == "length":
                last_err = f"finish_reason=length 截断(输出{len(content)}字)"
            elif validator is None or validator(content):
                with _cache_lock:
                    tmp = cfile.with_suffix(".tmp")
                    tmp.write_text(content, encoding="utf-8")
                    os.replace(tmp, cfile)
                return content
            else:
                last_err = f"未通过校验(长度{len(content)}): {content[:100]}"
        except urllib.error.HTTPError as e:
            last_err = f"HTTP {e.code}: {e.read().decode('utf-8', 'ignore')[:120]}"
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
        wait = min(35.0, 3.0 * (1.6 ** min(attempt, 6))) + random.uniform(1, 4)
        time.sleep(wait)
    raise RuntimeError(f"[{tag}] 多次重试仍失败: {last_err}")


def strip_quotes(s: str) -> str:
    s = s.strip().strip("“”\"'‘’")
    return s.strip("…...").strip()


def parse_full_review(text: str, ref_len: int) -> dict | None:
    if "===修订译文===" not in text:
        return None
    head, rev = text.rsplit("===修订译文===", 1)
    rev = rev.strip()
    rev = re.sub(r"^(?:修订后)?译文[:：]\s*", "", rev)
    # 若模型残留结尾分隔线去掉
    rev = rev.split("\n===")[0].strip() if "\n===" in rev else rev
    if len(rev) < int(ref_len * 0.6):
        return None
    issues = []
    hsec = head.split("===问题清单===")[-1]
    for line in hsec.splitlines()[:20]:
        line = line.strip()
        if not line or "最多列" in line or line.startswith("```") or line in ("无", "无问题", "无硬错误"):
            continue
        line = re.sub(r"^[-*\d.、\s]+", "", line)
        parts = re.split(r"[｜|]", line, maxsplit=1)
        q = strip_quotes(parts[0])
        q = re.sub(r"^(?:原句|片段|原文片段|译文片段)[:：]\s*", "", q)
        if 2 <= len(q) <= 60:
            issues.append({"quote": q, "problem": parts[1].strip() if len(parts) > 1 else ""})
    return {"issues": issues, "revised": rev}


def parse_patch_lines(text: str, source_text: str) -> list[dict]:
    """解析 '原句片段 => 修正片段' 格式，只保留 quote 逐字存在于原译文中的行。"""
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line or "=>" not in line and "→" not in line:
            continue
        if any(k in line for k in ("无错误", "无问题", "示例", "原片段", "格式")):
            continue
        parts = re.split(r"=>|→", line, maxsplit=1)
        q = strip_quotes(re.sub(r"^[-*\s]+", "", parts[0]))
        f = strip_quotes(parts[1].strip())
        # 去掉 fix 里模型附注的括号说明
        f = re.sub(r"（(?:无错误|无需修改)[^）]*）$", "", f).strip()
        if 2 <= len(q) <= 50 and q in source_text:
            if sum(1 for x in out if x["quote"] == q and x["fix"] == f) < 2:
                out.append({"quote": q, "fix": f, "reason": ""})
    return out


# ──────────────────────────────────────────────────────────────
# 2. 确定性受控错误注入
# ──────────────────────────────────────────────────────────────
def split_sentences_spans(text: str) -> list[tuple[int, int]]:
    spans = []
    start = 0
    for m in re.finditer(r"[。！？]", text):
        end = m.end()
        if end > start:
            spans.append((start, end))
        start = end
    if start < len(text):
        spans.append((start, len(text)))
    return [(s, e) for s, e in spans if text[s:e].strip()]


def find_injection_candidates(sent: str) -> list[tuple]:
    """返回候选 (kind, op_type, rel_s, rel_e, replace_text, anchor_len)，偏移相对于 sent。"""
    ops = []
    m_neg = re.search(r"不[会能敢愿曾再]", sent)
    if m_neg:
        ops.append(("negation_flip", "del", m_neg.start(), m_neg.start() + 1, "", 2))
    else:
        m_neg2 = re.search(r"没有", sent)
        if m_neg2:
            ops.append(("negation_flip", "rep", m_neg2.start(), m_neg2.end(), "有", 0))
    m_phr = next((m for m in re.finditer(r"[\u4e00-\u9fff]{2,3}的[\u4e00-\u9fff]{2,3}", sent) if m.start() > 2 and (m.end() - m.start()) <= 7), None)
    if m_phr:
        ops.append(("phrase_omission", "del", m_phr.start(), m_phr.end(), "", 4))
    m_num = re.search(r"(十[一二三四五六七八九]?|[一二三四五六七八九]十|\d{1,3})(?=[年月天英里个次岁人])", sent)
    if m_num:
        orig = m_num.group(1)
        bad = "三十" if orig != "三十" else "五十"
        ops.append(("number_swap", "rep", m_num.start(), m_num.end(), bad, 0))
    if sent.rstrip().endswith("。"):
        pos = sent.rstrip().rfind("。")
        slang = "，简直赢麻了" if len(sent) % 2 == 0 else "，属实有点破防"
        ops.append(("register_anachronism", "ins_before_punct", pos, pos, slang, 0))
    return ops


def inject_errors(base_zh: str, seg_id: str, target_kinds: list[str]) -> tuple[str, list[dict]]:
    sspans = split_sentences_spans(base_zh)
    # 优先选择长度足够的句子（从前到后挑不同的句子）
    usable = [(s, e) for s, e in sspans if e - s >= 8] or sspans
    picks = []
    used_span_idx = set()
    # 为 3 个目标类型各选一句可用的句子
    for kind in target_kinds:
        found = None
        for idx, (s, e) in enumerate(usable):
            if idx in used_span_idx:
                continue
            sent = base_zh[s:e]
            ops = find_injection_candidates(sent)
            op = next((o for o in ops if o[0] == kind), None)
            if op:
                found = (s, e, op)
                used_span_idx.add(idx)
                break
        if found:
            picks.append((kind, found[0], found[1], found[2]))

    # 若某种类型找不到合适位置，从剩余句子补漏凑满 3 个（优先 phrase_omission / anachronism）
    fallback_order = ["phrase_omission", "negation_flip", "register_anachronism", "number_swap"]
    for s_idx, (s, e) in enumerate(usable):
        if len(picks) >= 3:
            break
        if s_idx in used_span_idx:
            continue
        ops = find_injection_candidates(base_zh[s:e])
        if ops:
            op = ops[0]
            picks.append((op[0], s, e, op))
            used_span_idx.add(s_idx)

    # 从后往前应用局部编辑，避免偏移失效，然后计算 corrupt 上的新区间
    edits = []
    for kind, s, e, op in picks:
        _, op_type, rs, re_, txt, anchor_len = op
        # rs, re_ 是相对于 sent 的偏移
        sent = base_zh[s:e]
        if op_type == "del":
            new_seg = sent[:rs] + sent[re_:]
            # 锚定区间：紧接删除点之后的 anchor_len 个字（确保非空）
            a_start = rs
            a_end = min(len(new_seg), rs + anchor_len)
            if a_end <= a_start:
                a_start, a_end = max(0, rs - anchor_len), rs
            edits.append((s, e, new_seg, kind, (a_start, a_end), sent[rs:re_], ""))
        elif op_type == "rep":
            new_seg = sent[:rs] + txt + sent[re_:]
            edits.append((s, e, new_seg, kind, (rs, rs + len(txt)), sent[rs:re_], txt))
        elif op_type == "ins_before_punct":
            new_seg = sent[:rs] + txt + sent[rs:]
            edits.append((s, e, new_seg, kind, (rs, rs + len(txt)), "", txt))

    edits.sort(key=lambda x: x[0], reverse=True)
    corrupt = base_zh
    placed = []
    for s, e, new_seg, kind, (as_, ae_), orig_t, bad_t in edits:
        corrupt = corrupt[:s] + new_seg + corrupt[e:]
        # 新区间在最终 corrupt 中的绝对位置（后面还有更早位置的编辑会加偏移，统一最后再算）
        placed.append({"s_sent": s, "e_sent": e, "new_sent": new_seg, "kind": kind, "rel_span": (as_, ae_), "orig_text": orig_t, "bad_text": bad_t})
    placed.sort(key=lambda d: d["s_sent"])

    # 重新精确映射绝对坐标
    delta = 0
    final = []
    for p in placed:
        abs_sent_start = p["s_sent"] + delta
        abs_sent_end = abs_sent_start + len(p["new_sent"])
        rs, re_ = p["rel_span"]
        final.append({
            "kind": p["kind"],
            "start": abs_sent_start + rs,
            "end": abs_sent_start + re_,
            "orig_text": p["orig_text"],
            "bad_text": p["bad_text"],
        })
        delta += len(p["new_sent"]) - (p["e_sent"] - p["s_sent"])
        _ = abs_sent_end
    # 校验不相交
    for a, b in zip(final, final[1:]):
        assert a["end"] <= b["start"], f"注入区间重叠: {a} vs {b}"
        assert b["end"] > b["start"], f"注入区间为空: {b}"
    for it in final:
        it["passage_id"] = seg_id
        it["bad_text"] = corrupt[it["start"]:it["end"]]
    return corrupt, final


# ──────────────────────────────────────────────────────────────
# 3. 局部补丁应用与审计臂
# ──────────────────────────────────────────────────────────────
def apply_quote_patches(text: str, issues: list[dict]) -> tuple[str, dict]:
    """按 quote 精确局部替换：同一 quote 多次出现时按出现顺序配对，避免只改第一处。"""
    positions_cache: dict[str, list[int]] = {}
    used_counts: dict[str, int] = {}
    patches = []
    unapplied = 0
    noop = 0
    for it in issues:
        if not isinstance(it, dict):
            continue
        q = str(it.get("quote", "")).strip()
        f = it.get("fix", "")
        if not isinstance(f, str) or len(q.strip("…...")) < 2:
            continue
        q_clean = q.strip("…...")
        f_clean = f.strip()
        if q_clean not in positions_cache:
            pos_list = []
            st = 0
            while True:
                i = text.find(q_clean, st)
                if i < 0:
                    break
                pos_list.append(i)
                st = i + 1
            positions_cache[q_clean] = pos_list
        pos_list = positions_cache[q_clean]
        k = used_counts.get(q_clean, 0)
        if k >= len(pos_list):
            unapplied += 1
            continue
        used_counts[q_clean] = k + 1
        if q_clean == f_clean:
            noop += 1
            continue
        pos = pos_list[k]
        patches.append((pos, pos + len(q_clean), f_clean))

    patches.sort(key=lambda x: x[0])
    kept = []
    last_end = -1
    for s0, e0, f0 in patches:
        if s0 >= last_end:
            kept.append((s0, e0, f0))
            last_end = e0
    out = text
    for s0, e0, f0 in reversed(kept):
        out = out[:s0] + f0 + out[e0:]
    return out, {"applied_patches": len(kept), "unapplied_patches": unapplied, "noop_patches": noop}


AUDIT_MODEL = os.environ.get("AUDIT_CHECKER_MODEL", "glm-4-flash")


def run_arm(arm: str, seg: dict, cache_dir: Path) -> dict:
    src, corrupt = seg["source"], seg["corrupt"]
    base_prompt_part = f"【英文原文】\n{src}\n\n【中文译文】\n{corrupt}"

    if arm == "A0_no_audit":
        return {"revised": corrupt, "issues": [], "patch_info": {}}

    if arm in ("A1_free_full_review", "A2_checklist_full_review"):
        if arm == "A1_free_full_review":
            instruction = "请对照英文原文审阅下面这段中文译文，修正漏译、误译、语气不自然之处，并适度润色使中文更流畅优美。"
        else:
            instruction = (
                "请对照英文原文，按以下 5 项核查清单逐项检查译文，修正发现的问题并输出修改后的全文（可顺带润色）：\n"
                "1) 漏译原文细节；2) 否定、因果、转折逻辑译反或译弱；3) 数字、时间、数量不准确；4) 人名称谓前后不一致；5) 现代网梗或AI腔。"
            )
        user = (
            "你是一位资深文学翻译审校。" + instruction + "\n"
            "严格按以下纯文本格式输出（不要用JSON，不要用代码块，清单最多列8条）：\n"
            "===问题清单===\n"
            "- 译文原句片段 | 问题简述\n"
            "===修订译文===\n"
            "（这里写修改后的完整中文译文，不要写任何额外说明）\n\n"
            + base_prompt_part
        )
        def _vf(t: str, rl=len(corrupt)) -> bool:
            return parse_full_review(t, rl) is not None
        raw = chat_raw(AUDIT_MODEL, "你是文学翻译审校专家，严格按用户指定的纯文本分隔格式输出。", user, 4096, 0.3,
                       cache_dir, f"{arm}_{AUDIT_MODEL}_{seg['id']}", validator=_vf)
        parsed = parse_full_review(raw, len(corrupt))
        return {"revised": parsed["revised"], "issues": parsed["issues"], "patch_info": {}}

    # A3 / A4：只开处方不动全文
    common_tail = (
        "【严禁润色】：意思没错的句子绝不要改，最多只挑 4 处最严重的！\n"
        "输出格式：每行一条，严格为「错句汉字 => 改正汉字」，左边必须是上面【中文译文】里照抄的 4-12 个汉字，严禁英文、严禁引号、严禁超过 6 行。\n"
        "右边必须是真正改正后的中文，不能把左边原样再抄一遍。若没有硬错误只写一行：无\n\n"
        + base_prompt_part
    )
    if arm == "A3_find_only_patch":
        user = (
            "你是一名只挑硬错误的校对员。对照英文原文检查下面的中文译文，只找明确的硬错误："
            "漏译原文信息、否定或逻辑反转、数字错误、明显的现代网梗或语体突兀。\n" + common_tail
        )
        tag_prefix = f"A3_find_only_patch_{AUDIT_MODEL}_{seg['id']}"
        rule_cnt = 0
    elif arm == "A4_rule_plus_patch":
        slang_hits = detect_era_slang(corrupt)
        rule_notes = []
        for w, pos in slang_hits:
            snip = corrupt[max(0, pos - 10): min(len(corrupt), pos + 12)]
            rule_notes.append(f"- 位置{pos}附近命中现代网络流行语「{w}」，上下文：…{snip}…")
        alert_block = ("\n【确定性规则预扫告警】（请核实并给出修正；也请继续检查规则漏掉的其他硬错误）\n"
                       + "\n".join(rule_notes) + "\n") if rule_notes else "\n【确定性规则预扫】未发现网梗命中，请重点检查漏译、否定反转、数字错误。\n"
        user = (
            "你是一名配合规则工具的校对员。只处理硬错误（漏译原文信息、否定/逻辑错误、数字错误、时代语域错位）。\n"
            + alert_block + "\n" + common_tail
        )
        tag_prefix = f"A4_rule_plus_patch_{AUDIT_MODEL}_{seg['id']}"
        rule_cnt = len(rule_notes)
    else:
        raise ValueError(arm)

    def _vfind(t: str) -> bool:
        if not t.strip() or "===" in t:
            return False
        # 若包含 => 解析不出任何有效 quote 且全文也不是明确的“无”，判不合格
        parsed = parse_patch_lines(t, corrupt)
        if parsed:
            return True
        return bool(re.fullmatch(r"[\s无。\d\.\-]+", t))

    raw = chat_raw(AUDIT_MODEL, "你是极简校对员，最多输出 6 行中文对中文替换，总字数不超过 200 字。", user, 1024, 0.1,
                   cache_dir, tag_prefix, validator=_vfind)
    issues = parse_patch_lines(raw, corrupt)
    rev, pinfo = apply_quote_patches(corrupt, issues)
    return {"revised": rev, "issues": issues, "patch_info": pinfo, "rule_alert_count": rule_cnt}


# ──────────────────────────────────────────────────────────────
# 4. 客观指标计算
# ──────────────────────────────────────────────────────────────
def quote_positions(text: str, quote: str) -> list[tuple[int, int]]:
    q = quote.strip().strip("…...")
    if len(q) < 2:
        return []
    out = []
    start = 0
    while True:
        i = text.find(q, start)
        if i < 0:
            break
        out.append((i, i + len(q)))
        start = i + 1
    return out


def compute_metrics(corrupt: str, issues: list[dict], revised: str, injected: list[dict]) -> dict:
    inj_ranges = [(it["start"], it["end"]) for it in injected]
    matched_injections = set()
    extra_alerts = 0
    for iss in issues:
        if not isinstance(iss, dict):
            extra_alerts += 1
            continue
        q = str(iss.get("quote", ""))
        qs_list = quote_positions(corrupt, q)
        hit_any = False
        for qs, qe in qs_list:
            for idx, (s, e) in enumerate(inj_ranges):
                # quote 与注入区间相交或距离在 4 字内（含前后语境）视为命中该注入点
                if qs <= e + 4 and qe >= s - 4:
                    matched_injections.add(idx)
                    hit_any = True
        if not hit_any:
            extra_alerts += 1

    # 非注入区与注入区的字符改动统计（基于 SequenceMatcher 对齐）
    in_span = [False] * len(corrupt)
    for s, e in inj_ranges:
        for i in range(s, e):
            in_span[i] = True

    non_inj_total = sum(1 for x in in_span if not x)
    non_inj_deleted = 0
    non_inj_inserted = 0
    inj_deleted = 0

    sm = difflib.SequenceMatcher(None, corrupt, revised, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        if tag in ("replace", "delete"):
            non_inj_deleted += sum(1 for i in range(i1, i2) if not in_span[i])
            inj_deleted += sum(1 for i in range(i1, i2) if in_span[i])
        if tag in ("insert", "replace"):
            # 纯插入（或替换时多出来的字）若发生在非注入区间隙，记为非注入区插入改动
            new_chars = max(0, j2 - j1)
            if tag == "insert":
                anchor_in_inj = (i1 < len(in_span) and in_span[i1]) or (i1 > 0 and in_span[i1 - 1])
                if not anchor_in_inj:
                    non_inj_inserted += new_chars

    inj_total_chars = sum(e - s for s, e in inj_ranges)
    return {
        "detected": len(matched_injections),
        "total_injected": len(inj_ranges),
        "recall": round(len(matched_injections) / max(1, len(inj_ranges)), 4),
        "extra_alerts": extra_alerts,
        "non_inj_chars": non_inj_total,
        "non_inj_deleted": non_inj_deleted,
        "non_inj_inserted": non_inj_inserted,
        # 非注入区改动率（删改原文字 + 插入新字）
        "over_edit_ratio": round((non_inj_deleted + non_inj_inserted) / max(1, non_inj_total), 4),
        "injected_edit_ratio": round(inj_deleted / max(1, inj_total_chars), 4),
        "residual_slang_count": len(detect_era_slang(revised)),
    }


# ──────────────────────────────────────────────────────────────
# 5. 补充盲审（A1 全篇自由审改 vs A3 局部补丁）
# ──────────────────────────────────────────────────────────────
def judge_one_order(src: str, code_x: str, tx: str, code_y: str, ty: str, cache_dir: Path, tag: str) -> str:
    user = (
        "你是英美文学中文译本评审。比较同一英文段落的两个中文译本，选出整体文学阅读体验更好的一稿。\n"
        f"只输出两个代号之一（{code_x} 或 {code_y}），若确实难分出高下输出 tie，不要输出其他任何内容。\n\n"
        f"【英文原文】\n{src}\n\n【译本 {code_x}】\n{tx}\n\n【译本 {code_y}】\n{ty}"
    )
    txt = chat_raw(JUDGE_MODEL, "你是严谨简明的翻译评审。", user, 50, 0.0, cache_dir, tag,
                   validator=lambda t: code_x in t or code_y in t or "tie" in t.lower())
    if "tie" in txt.lower():
        return "tie"
    return code_x if code_x in txt else (code_y if code_y in txt else "tie")


def judge_pair(src: str, ta: str, tb: str, cache_dir: Path, tag: str) -> str:
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    rng = random.Random(hashlib.md5(tag.encode()).hexdigest())
    code_a = "".join(rng.choice(alphabet) for _ in range(4))
    code_b = "".join(rng.choice(alphabet) for _ in range(4))
    if code_a == code_b:
        code_b = code_a[:-1] + ("7" if code_a[-1] != "7" else "8")
    r1 = judge_one_order(src, code_a, ta, code_b, tb, cache_dir, f"{tag}_ord1")
    r2 = judge_one_order(src, code_b, tb, code_a, ta, cache_dir, f"{tag}_ord2")

    def winner(r, first_code, second_code):
        return "A" if r == first_code else ("B" if r == second_code else "tie")

    w1 = winner(r1, code_a, code_b)
    w2 = winner(r2, code_b, code_a)
    return w1 if w1 == w2 and w1 != "tie" else "tie"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "results_agent_value_audit.json"))
    ap.add_argument("--cache-dir", default="/tmp/agent_audit_cache")
    ap.add_argument("--skip-judge", action="store_true")
    args = ap.parse_args()

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out)

    corpus = json.loads((ROOT / "benchmarks" / "corpus_passages.json").read_text(encoding="utf-8"))
    raw_segs = corpus["exp3_segments"][:12]
    log(f"共 {len(raw_segs)} 个英文段落，STRONG={STRONG_MODEL}")

    # Step 1: 生成共享基线直译（STRONG_MODEL 生成，所有审计臂共享同一底稿）
    # 基线用纯文本缓存函数（因为译文本身不是 JSON）
    bases: dict[str, str] = {}
    def _gen_base_text(pair):
        idx, src = pair
        sid = f"seg_{idx:02d}"
        cfile = cache_dir / f"base_text_{sid}.txt"
        if cfile.exists() and len(cfile.read_text(encoding="utf-8")) > 50:
            return sid, cfile.read_text(encoding="utf-8")
        api_key = os.environ["ZHIPU_API_KEY"]
        user = f"请将下面这段英文文学作品翻译成地道、有文学质感的中文，不遗漏细节，不添加解释。只输出中文译文。\n\n{src}"
        body = {"model": STRONG_MODEL, "messages": [{"role": "system", "content": "你是文学翻译家，只输出译文正文。"},
                                                   {"role": "user", "content": user}],
                "temperature": 0.3, "max_tokens": 4096, "thinking": {"type": "disabled"}}
        for att in range(10):
            try:
                req = urllib.request.Request(BASE_URL, data=json.dumps(body, ensure_ascii=False).encode(),
                                             headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
                with urllib.request.urlopen(req, timeout=150) as r:
                    txt = json.loads(r.read().decode())["choices"][0]["message"]["content"].strip()
                if len(txt) >= 50:
                    cfile.write_text(txt, encoding="utf-8")
                    return sid, txt
            except Exception as e:
                log(f"基线 {sid} 第{att+1}次失败: {str(e)[:80]}")
            time.sleep(min(45, 5 * 1.7 ** min(att, 6)) + random.uniform(1, 4))
        raise RuntimeError(f"基线 {sid} 生成失败")

    with ThreadPoolExecutor(max_workers=3) as ex:
        for sid, txt in ex.map(_gen_base_text, enumerate(raw_segs)):
            bases[sid] = txt
    log(f"基线直译完成 {len(bases)}/12")

    # Step 2: 注入
    # 先验证网梗短语是否被项目自带正则命中
    assert detect_era_slang("他今天简直赢麻了。") or detect_era_slang("真是让人破防。"), "预设网梗未被 voice_profile 正则覆盖，请检查"

    segs = []
    all_injected = []
    kinds_cycle = ["negation_flip", "phrase_omission", "register_anachronism", "number_swap"]
    for idx, src in enumerate(raw_segs):
        sid = f"seg_{idx:02d}"
        # 循环错位类型优先级，保证各类型样本数尽量均衡
        tk = [kinds_cycle[idx % 4], kinds_cycle[(idx + 1) % 4], kinds_cycle[(idx + 2) % 4]]
        corrupt, inj = inject_errors(bases[sid], sid, tk)
        for j, it in enumerate(inj):
            it["global_id"] = len(all_injected) + 1
            it["kind_idx"] = j
            all_injected.append(it)
        segs.append({"id": sid, "source": src, "corrupt": corrupt, "injected": inj})

    kind_counts = {}
    for it in all_injected:
        kind_counts[it["kind"]] = kind_counts.get(it["kind"], 0) + 1
    log(f"注入完成：{len(all_injected)} 个错误点，类型分布: {kind_counts}")

    arms = ["A1_free_full_review", "A2_checklist_full_review", "A3_find_only_patch", "A4_rule_plus_patch"]
    results = {}

    # 逐臂并发跑（保持每臂内并发，便于观测进度）
    for arm in arms:
        t0 = time.time()
        log(f"开始 {arm} ...")
        with ThreadPoolExecutor(max_workers=3) as ex:
            outs = list(ex.map(lambda s: run_arm(arm, s, cache_dir), segs))
        arm_segs = []
        for seg, out in zip(segs, outs):
            m = compute_metrics(seg["corrupt"], out["issues"], out["revised"], seg["injected"])
            arm_segs.append({"id": seg["id"], "metrics": m, "patch_info": out.get("patch_info", {}),
                             "rule_alert_count": out.get("rule_alert_count", 0)})
        n_segs = len(arm_segs)
        total_det = sum(x["metrics"]["detected"] for x in arm_segs)
        total_inj = sum(x["metrics"]["total_injected"] for x in arm_segs)
        non_inj_total = sum(x["metrics"]["non_inj_chars"] for x in arm_segs)
        non_inj_del = sum(x["metrics"]["non_inj_deleted"] for x in arm_segs)
        non_inj_ins = sum(x["metrics"]["non_inj_inserted"] for x in arm_segs)
        summary = {
            "overall_recall": round(total_det / total_inj, 4),
            "overall_over_edit_ratio": round((non_inj_del + non_inj_ins) / non_inj_total, 4),
            "non_inj_deleted_ratio": round(non_inj_del / non_inj_total, 4),
            "non_inj_inserted_ratio": round(non_inj_ins / non_inj_total, 4),
            "overall_injected_edit_ratio": round(sum(x["metrics"]["injected_edit_ratio"] * 1 for x in arm_segs) / n_segs, 4),
            "extra_alerts_per_seg": round(sum(x["metrics"]["extra_alerts"] for x in arm_segs) / n_segs, 2),
            "applied_patches_total": sum(x["patch_info"].get("applied_patches", 0) for x in arm_segs),
            "unapplied_patches_total": sum(x["patch_info"].get("unapplied_patches", 0) for x in arm_segs),
            "noop_patches_total": sum(x["patch_info"].get("noop_patches", 0) for x in arm_segs),
            "residual_slang_total": sum(x["metrics"]["residual_slang_count"] for x in arm_segs),
            "duration_s": round(time.time() - t0, 1),
        }
        # 分错误类型的检出率
        by_kind = {}
        for seg, out in zip(segs, outs):
            for it in seg["injected"]:
                s, e = it["start"], it["end"]
                hit = False
                for iss in out["issues"]:
                    if not isinstance(iss, dict):
                        continue
                    for qs, qe in quote_positions(seg["corrupt"], str(iss.get("quote", ""))):
                        if qs <= e + 4 and qe >= s - 4:
                            hit = True
                            break
                    if hit:
                        break
                k = it["kind"]
                by_kind.setdefault(k, [0, 0])
                by_kind[k][1] += 1
                if hit:
                    by_kind[k][0] += 1
        summary["recall_by_kind"] = {k: {"hits": v[0], "total": v[1], "recall": round(v[0] / max(1, v[1]), 3)} for k, v in sorted(by_kind.items())}
        results[arm] = {"summary": summary, "per_segment": arm_segs}
        log(f"{arm} 完成({summary['duration_s']}s): 检出率={summary['overall_recall']} 非注入区改动率={summary['overall_over_edit_ratio']} 额外告警/段={summary['extra_alerts_per_seg']}")
        # 保存阶段性结果，支持断点
        out_path.write_text(json.dumps({"meta": {"base_model": STRONG_MODEL, "audit_model": AUDIT_MODEL, "n_segments": len(segs), "kind_counts": kind_counts}, "arms": results}, ensure_ascii=False, indent=2), encoding="utf-8")

    # Step 5: 盲审（A1 全篇自由审改 vs A3 局部补丁）基于 corrupt 稿的修订结果
    if not args.skip_judge:
        log("开始 A1 vs A3 双序盲审 ...")
        # 重新读取缓存即可，无额外重算开销
        a1_revs = [run_arm("A1_free_full_review", s, cache_dir)["revised"] for s in segs]
        a3_revs = [run_arm("A3_find_only_patch", s, cache_dir)["revised"] for s in segs]
        with ThreadPoolExecutor(max_workers=3) as ex:
            pairs = list(ex.map(lambda i: judge_pair(segs[i]["source"], a1_revs[i], a3_revs[i], cache_dir, f"blind_{segs[i]['id']}"), range(len(segs))))
        # judge_pair 返回 A 代表 ta=A1, B 代表 tb=A3
        tally = {"A1_win": pairs.count("A"), "A3_win": pairs.count("B"), "tie": pairs.count("tie")}
        results["blind_A1_vs_A3"] = tally
        log(f"盲审结果 (A1全篇自由审改 vs A3局部补丁): {tally}")

    final_payload = {
        "meta": {
            "base_model": STRONG_MODEL, "audit_model": AUDIT_MODEL, "judge_model": JUDGE_MODEL, "n_segments": len(segs), "n_injected": len(all_injected),
            "kind_counts": kind_counts,
            "method_note": "代码精准注入已知真值错误，检出率与过度编辑率纯代码计算，无 LLM 裁判参与主指标。同一基线稿注入，消除采样方差。",
        },
        "arms": results,
        "corrupt_samples": [{"id": s["id"], "injected": s["injected"]} for s in segs],
    }
    out_path.write_text(json.dumps(final_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"全部完成，已写入 {out_path}")


if __name__ == "__main__":
    main()
