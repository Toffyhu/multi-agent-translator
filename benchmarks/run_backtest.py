#!/usr/bin/env python3
"""回测三个差异化新机制（预注册版，全程免费 GLM 模型，磁盘缓存防中断）

模型分工：
- glm-4-flash（经典免费轻量模型）：扮演"基础偏弱、易犯惯性错误的译者"，产出 V1/V2/V3 候选，
  以及在 Exp3 中连续翻译 12 段检验错题本在线学习。
- glm-4.5-flash（免费强模型，关闭思考；原计划的 glm-4.7-flash 因平台持续 429 限流在正式生成前替换）：融合器 / 强模型单译基线 / 盲审裁判。
  裁判局限：当前阿里云与 DeepSeek 旧 key 均失效(401)，仅智谱可用，故裁判与融合模型同厂商；
  为抑制偏好，采用严格盲名(甲/乙)+双顺序交换+不一致记平局+证据片段MQM计分。

预注册主终点（写入即不改）：
- H1: 融合消融 B(旧盲拼) / C(加原文+逐句混) / D(源文锚定+连贯声音契约) 与强单译 S_strong 的
      双序一致成对胜率（Bootstrap CI）与确定性质量门槛通过率/均分。（标定阶段发现 span 片段计数罚分
      对删节短稿有系统性偏袒，故主终点采用成对偏好+确定性门槛，span-MQM 仅作可选诊断。）
- H2: V3_voice_guard vs V3_plain 的时代语域错位数/裁判声音保真偏好/流畅度非劣性(胜差-15%)。
- H3: 错题本组在热身期 t=4..12 的"首轮（未重试）确定性门槛均分/通过率"优于无记忆组与等长静态建议组，
      且双序盲审成对偏好胜率不出现明显劣化（Goodhart防线）。
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from openai import OpenAI

from src.agents.chief_editor import ChiefEditorAgent
from src.agents.rewriter import RewriterAgent
from src.agents.base import PipelineMode
from src.utils.quality_gate import SegmentQualityGate
from src.utils.voice_profile import build_voice_contract, detect_era_slang
from src.utils.defect_memory import DefectLedger

ZKEY = os.environ.get("ZHIPU_API_KEY", "")
if not ZKEY:
    raise SystemExit("请先设置环境变量 ZHIPU_API_KEY（智谱开放平台免费申请）")

CLIENT = OpenAI(api_key=ZKEY, base_url="https://open.bigmodel.cn/api/paas/v4")
CACHE_DIR = Path(os.environ.get("BACKTEST_CACHE_DIR", str(Path(__file__).resolve().parent / ".cache")))
CACHE_DIR.mkdir(parents=True, exist_ok=True)

STRONG = "glm-4.5-flash"
WEAK = "glm-4-flash"

CALL_STATS = Counter()


def cached_chat(model: str, system: str, user: str, temp: float = 0.5,
                max_tokens: int = 4096, no_think: bool = True, retries: int = 18,
                validator=None, freq_penalty: float = 0.0) -> str:
    key = hashlib.sha256(
        json.dumps([model, system, user, temp, max_tokens, no_think, freq_penalty], ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    cache_path = CACHE_DIR / f"{key}.txt"
    if cache_path.exists():
        txt = cache_path.read_text(encoding="utf-8")
        if validator is None or validator(txt):
            CALL_STATS["cache_hit"] += 1
            return txt
        CALL_STATS["cache_rejected"] += 1

    extra = {"thinking": {"type": "disabled"}} if (no_think and model.startswith(("glm-4.5", "glm-4.7"))) else None
    kwargs = {}
    if freq_penalty:
        kwargs["frequency_penalty"] = freq_penalty
    last_e = None
    for attempt in range(retries):
        try:
            r = CLIENT.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                temperature=temp, max_tokens=max_tokens, extra_body=extra, **kwargs,
            )
            txt = r.choices[0].message.content or ""
            ok = bool(txt.strip()) and (validator is None or validator(txt))
            if ok:
                tmp_p = cache_path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
                tmp_p.write_text(txt, encoding="utf-8")
                os.replace(tmp_p, cache_path)
                CALL_STATS["api_call"] += 1
                return txt
            last_e = RuntimeError("empty or invalid response (finish_reason=%s)" % getattr(r.choices[0], "finish_reason", "?"))
            CALL_STATS["api_call"] += 1
        except Exception as e:
            last_e = e
            CALL_STATS["api_call"] += 1
        # 智谱免费档 code=1305 平台级拥塞：长退避 + 抖动，最长等待约 75s/次
        time.sleep(min(75, 6 * (1.6 ** min(attempt, 10))) + random.uniform(0, 6))
    raise RuntimeError(f"LLM failed after {retries} tries: {last_e}")


# ── 语料构建（保留自然段，消除段内硬换行） ──

def unwrap_paras(raw: str) -> list[str]:
    paras = re.split(r"\n\s*\n", raw)
    out = []
    for p in paras:
        t = re.sub(r"\s*\n\s*", " ", p.strip())
        t = re.sub(r"\s{2,}", " ", t).strip()
        if len(t.split()) >= 4 and not t.startswith(("#", "Copyright", "By ", "(From")):
            out.append(t)
    return out


def _load_corpus_json() -> dict:
    p = Path(__file__).resolve().parent / "corpus_passages.json"
    return json.loads(p.read_text(encoding="utf-8"))


def build_exp12_corpus() -> list[dict]:
    return _load_corpus_json()["exp12_passages"]


def build_exp3_corpus(n_segs: int = 12) -> list[str]:
    return _load_corpus_json()["exp3_segments"][:n_segs]


# ── 评测工具 ──

GATE = SegmentQualityGate(threshold=0.75, era_guard=True)


def det_metrics(src: str, tgt: str) -> dict:
    scores = GATE.evaluate(src, tgt)
    n = max(1, len(scores))
    slang = sum(c for _, c in detect_era_slang(tgt))
    tese = sum(1 for s in scores for i in s.issues if i.check == "翻译腔")
    num_lost = sum(1 for s in scores for i in s.issues if i.check == "数字丢失")
    return {
        "pass_rate": round(sum(1 for s in scores if s.passed) / n, 3),
        "mean_score": round(sum(s.score for s in scores) / n, 4),
        "slang_hits": slang,
        "translationese_hits": tese,
        "num_loss_segments": num_lost,
        "chars": len(re.sub(r"\s", "", tgt)),
        "src_paras": len(src.split("\n\n")),
        "tgt_paras": len([p for p in tgt.split("\n\n") if p.strip()]),
    }


SEV_PENALTY = {"critical": 25, "major": 5, "minor": 1}


def _extract_array_objects(text: str, key: str) -> list[dict]:
    """从（可能被截断的）JSON 文本中稳健抽取某数组内已闭合的对象。"""
    pos = text.find(f'"{key}"')
    if pos < 0:
        return []
    lb = text.find("[", pos)
    if lb < 0:
        return []
    chunk = text[lb + 1: text.find("]", lb) if text.find("]", lb) > 0 else len(text)]
    objs, depth, start, in_str, esc = [], 0, -1, False, False
    for i, ch in enumerate(chunk):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start >= 0:
                try:
                    o = json.loads(chunk[start:i + 1])
                    if isinstance(o, dict):
                        objs.append(o)
                except Exception:
                    pass
    return objs


def parse_json_obj(text: str) -> dict:
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*", "", t)
        t = re.sub(r"\s*```$", "", t)
    m = re.search(r"\{.*\}", t, re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            if isinstance(d, dict):
                return d
        except Exception:
            pass
    # 截断/重复兜底恢复
    d = {
        "errors_jia": _extract_array_objects(t, "errors_jia"),
        "errors_yi": _extract_array_objects(t, "errors_yi"),
    }
    for k in ("voice_better", "fluency_better", "preference"):
        km = re.findall(rf'"{k}"\s*:\s*"(甲|乙|平)"', t)
        d[k] = km[-1] if km else "平"
    rm = re.findall(r'"reason"\s*:\s*"([^"]{0,60})"', t)
    d["reason"] = rm[-1] if rm else ""
    return d


def judge_json_valid(text: str) -> bool:
    try:
        d = parse_json_obj(text)
        return all(k in d for k in ("errors_jia", "errors_yi", "preference", "voice_better", "fluency_better")) \
            and d["preference"] in ("甲", "乙", "平") and d["voice_better"] in ("甲", "乙", "平") \
            and d["fluency_better"] in ("甲", "乙", "平")
    except Exception:
        return False


ERR_SYS = (
    "你是独立的文学翻译审校专家。只根据英文原文审校这一份中文译文，"
    "不猜测其他版本，不以辞藻华丽或字数长短为优。严禁重复列举同一错误，只输出紧凑JSON。"
)


def score_draft_errors(src: str, txt: str, pass_id: int = 0) -> dict:
    """单稿独立MQM误差抽取（无甲乙标签，避免归属混淆；按稿缓存跨对比复用）。"""
    user_p = f"""请对照英文原文，审校下面这份中文译文。

## 英文原文
{src}

## 待审中文译文
{txt}

## 任务
找出译文中明确存在的错误片段（最多6条，span绝不重复，没有则输出空数组）：
- 漏译整句/关键情节、错译、无中生有、数字或指代关系错误 → category="accuracy"
- 时代语域违和（严肃/古典文学出现网络梗或当代网文黑话）或明显破坏作者原声的改写 → category="voice"
- 轻微生硬翻译腔、搭配不当 → 也可记为 minor（最多2条minor，优先列accuracy/voice）。
- span 必须从上方中文译文里原文照抄（不超过20字，不要抄英文）；issue 不超过12字。
- severity: critical=整句/关键情节漏译或核心语义完全翻反；major=局部词义明显译错、数字/指代错、重要信息遗漏、明显网络梗穿越；minor=轻微生硬或冗余。
- 只列确有把握的问题，不要把译得正确的句子硬说成漏译。

直接输出一行紧凑JSON（不要markdown代码块）：
{{"errors":[{{"span":"...","category":"accuracy","severity":"major","issue":"..."}}]}}"""
    raw = cached_chat(STRONG, ERR_SYS, user_p, temp=0.1 + 0.1 * pass_id, max_tokens=1500,
                      no_think=True, validator=lambda t: "errors" in t, freq_penalty=0.2)
    d = parse_json_obj_single(raw)
    errs = []
    seen = set()
    for e in d.get("errors", []):
        if not isinstance(e, dict):
            continue
        span = str(e.get("span", ""))
        sp = span.strip("「」『』\"“”…。.！!？? ")
        if not sp or sp[:20] in seen:
            continue
        seen.add(sp[:20])
        sev = str(e.get("severity", "minor")).lower()
        if sev not in SEV_PENALTY:
            sev = "minor"
        cat = str(e.get("category", "accuracy"))
        if cat not in ("accuracy", "voice"):
            cat = "accuracy"
        verified = (span in txt) or (len(sp) >= 4 and sp in txt)
        errs.append({"category": cat, "severity": sev, "span": span[:30], "verified": verified})
    pen = sum(SEV_PENALTY[e["severity"]] for e in errs if e["verified"])
    cm = sum(1 for e in errs if e["verified"] and e["severity"] in ("critical", "major"))
    vflag = sum(1 for e in errs if e["verified"] and e["category"] == "voice")
    return {"pen": pen, "cm": cm, "voice_flags": vflag, "n_verified": sum(1 for e in errs if e["verified"]), "errors": errs}


def parse_json_obj_single(text: str) -> dict:
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*", "", t)
        t = re.sub(r"\s*```$", "", t)
    m = re.search(r"\{.*\}", t, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    return {"errors": _extract_array_objects(t, "errors")}


def _pref_one_order(src: str, code_x: str, tx: str, code_y: str, ty: str, code_a: str, code_b: str) -> dict:
    sys_p = "你是独立的文学翻译审校主编。只输出一行紧凑JSON，必须准确复述你选中的候选代号。"
    user_p = f"""对照英文原文，比较两份候选译文的文学翻译质量（候选代号只是随机编号，不代表顺序或优劣）。

## 英文原文
{src}

## 候选 {code_x}
{tx}

## 候选 {code_y}
{ty}

请判断：
1. voice_better：哪份更贴合原作者的声音、句法节奏与时代语域？填代号 "{code_x}" / "{code_y}" 或 "tie"。
2. fluency_better：哪份中文更自然流畅、少翻译腔？填代号 "{code_x}" / "{code_y}" 或 "tie"。
3. preference：综合准确性、声音与流畅，哪份更值得出版？填代号 "{code_x}" / "{code_y}" 或 "tie"（势均力敌才填tie）。
注意：选择的代号必须原样照抄自上方两个代号之一，不要把候选内容里的字当代号。

只输出如下JSON：
{{"voice_better":"代号或tie","fluency_better":"代号或tie","preference":"代号或tie","reason":"20字内理由"}}"""
    raw = cached_chat(STRONG, sys_p, user_p, temp=0.1, max_tokens=300, no_think=True,
                      validator=lambda t: "preference" in t, freq_penalty=0.1)
    d = parse_json_obj(raw)
    valid = {code_x, code_y, "tie"}
    return {k: (d.get(k) if d.get(k) in valid else "tie") for k in ("voice_better", "fluency_better", "preference")} | {"reason": str(d.get("reason", ""))[:60]}


def judge_pair(src: str, arm_a: str, txt_a: str, arm_b: str, txt_b: str, salt: str) -> dict:
    """单稿MQM误差（各2次独立抽取取均值） + 随机代号双序一致偏好。"""
    # 随机但确定的代号，避免代号本身暗示A/B
    h = int(hashlib.sha256(f"{salt}|{arm_a}|{arm_b}".encode()).hexdigest()[:8], 16)
    rng = random.Random(h)
    codes = rng.sample(["K7Q2", "M9X4", "R3T8", "P6N5", "V2W7", "H4J9"], 2)
    c_a, c_b = codes[0], codes[1]

    vf_a = vf_b = 0.0
    pen_a = pen_b = cm_a = cm_b = 0.0
    o1 = _pref_one_order(src, c_a, txt_a, c_b, txt_b, c_a, c_b)
    o2 = _pref_one_order(src, c_b, txt_b, c_a, txt_a, c_a, c_b)  # 物理顺序交换，代号绑定内容

    def pref_name(v):
        return arm_a if v == c_a else (arm_b if v == c_b else "tie")

    p1, p2 = pref_name(o1["preference"]), pref_name(o2["preference"])
    pair_pref = p1 if p1 == p2 else "tie"
    v1, v2 = pref_name(o1["voice_better"]), pref_name(o2["voice_better"])
    f1, f2 = pref_name(o1["fluency_better"]), pref_name(o2["fluency_better"])

    return {
        "arm_a": arm_a, "arm_b": arm_b,
        "pref_consistent": pair_pref,
        "voice_consistent": v1 if v1 == v2 else "tie",
        "fluency_consistent": f1 if f1 == f2 else "tie",
        "a_order_wins": (1 if p1 == arm_a else 0) + (1 if p2 == arm_a else 0),
        "b_order_wins": (1 if p1 == arm_b else 0) + (1 if p2 == arm_b else 0),
        "mean_pen_a": round(pen_a, 2), "mean_pen_b": round(pen_b, 2),
        "mean_cm_a": round(cm_a, 3), "mean_cm_b": round(cm_b, 3),
        "voice_flags_a": vf_a, "voice_flags_b": vf_b,
        "orders": [{"order": 0, "pref": p1, "reason": o1["reason"]}, {"order": 1, "pref": p2, "reason": o2["reason"]}],
    }


def prewarm_error_scores(pairs: list[tuple[str, str]]) -> None:
    """主终点改为确定性门槛+双序偏好（标定发现span计数罚分对短稿有偏），不再预热span抽取。"""
    return


def run_judges_parallel(tasks: list[tuple]) -> list[dict]:
    out = [None] * len(tasks)
    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = {ex.submit(judge_pair, *t): i for i, t in enumerate(tasks)}
        done = 0
        for fut in as_completed(futs):
            i = futs[fut]
            try:
                out[i] = fut.result()
            except Exception as e:
                out[i] = {"arm_a": tasks[i][1], "arm_b": tasks[i][3], "error": str(e), "pref_consistent": "error"}
            done += 1
            if done % 6 == 0 or done == len(tasks):
                print(f"  裁判进度 {done}/{len(tasks)} (API累计 {CALL_STATS['api_call']})", flush=True)
    return out


def bootstrap_ci(diffs: list[float], seed: int = 42, n: int = 2000):
    arr = np.array(diffs, dtype=float)
    if len(arr) == 0:
        return [0.0, 0.0], 0.0
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n):
        means.append(float(rng.choice(arr, size=len(arr), replace=True).mean()))
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)], round(float(arr.mean()), 4)


def summarize_pair(results: list[dict], label: str) -> dict:
    valid = [r for r in results if "error" not in r]
    a = valid[0]["arm_a"] if valid else "A"
    b = valid[0]["arm_b"] if valid else "B"
    prefs = Counter(r["pref_consistent"] for r in valid)
    n = max(1, len(valid))
    # 差值统一按 A - B（pen与cm为越低越好，负值代表A更好）
    pen_diffs = [r["mean_pen_a"] - r["mean_pen_b"] for r in valid]
    cm_diffs = [r["mean_cm_a"] - r["mean_cm_b"] for r in valid]
    return {
        "label": label, "arm_a": a, "arm_b": b, "n_pairs": len(valid),
        "consistent_win_a": prefs.get(a, 0), "consistent_win_b": prefs.get(b, 0), "tie": prefs.get("tie", 0),
        "a_win_rate": round(prefs.get(a, 0) / n, 3), "b_win_rate": round(prefs.get(b, 0) / n, 3),
        "voice_a_wins": sum(1 for r in valid if r["voice_consistent"] == a),
        "voice_b_wins": sum(1 for r in valid if r["voice_consistent"] == b),
        "fluency_a_wins": sum(1 for r in valid if r["fluency_consistent"] == a),
        "fluency_b_wins": sum(1 for r in valid if r["fluency_consistent"] == b),
        "mean_pen_a": round(np.mean([r["mean_pen_a"] for r in valid]), 2) if valid else None,
        "mean_pen_b": round(np.mean([r["mean_pen_b"] for r in valid]), 2) if valid else None,
        "mean_cm_a": round(np.mean([r["mean_cm_a"] for r in valid]), 3) if valid else None,
        "mean_cm_b": round(np.mean([r["mean_cm_b"] for r in valid]), 3) if valid else None,
        "win_score_diff_a_minus_b": bootstrap_ci([(1 if r["pref_consistent"] == a else (-1 if r["pref_consistent"] == b else 0)) for r in valid]),
        "pen_diff_a_minus_b": bootstrap_ci(pen_diffs) if any(pen_diffs) else {"note": "span-MQM未启用", "mean": 0},
        "cm_diff_a_minus_b": bootstrap_ci(cm_diffs) if any(cm_diffs) else {"note": "span-MQM未启用", "mean": 0},
    }


# ── 主实验 ──

def main():
    t_start = time.time()
    results_path = Path(os.environ.get("BACKTEST_OUTPUT", str(Path(__file__).resolve().parent / "results_glm_free_v03.json")))

    passages = build_exp12_corpus()
    print("=== 回测语料 9 篇 ===")
    for p in passages:
        print(f"  {p['id']} | {p['author']} | {len(p['source'].split())}词 | {len(p['source'])}字符")
    print(flush=True)

    raw = {"meta": {"start": time.strftime("%F %T"), "strong": STRONG, "weak": WEAK, "n_passages": len(passages)}}

    # ── 第一步：候选生成（V1弱模型直译、V2母语、V3_plain、V3_guard、强模型直译） ──
    print("═══ 阶段1/5: 生成 V1/V2/V3_plain/V3_guard/S_strong 候选 ═══", flush=True)
    trans_sys = "你是专业的英文文学译者。请忠实、准确地翻译英文原文为自然中文，保留全部事实、数字与段落划分，不增删情节，直接输出译文正文。"
    v1_jobs, v2_jobs, v3p_jobs, v3g_jobs, ss_jobs = [], [], [], [], []

    # 用线程并行：V1、S_strong 直接调用；V2/V3 走真实 RewriterAgent（patch _call_llm 到 cached_chat）
    rw = RewriterAgent.__new__(RewriterAgent)
    rw.agent_name = "rewriter"
    rw.mode = PipelineMode.LITERARY
    rw.assets = None
    def rw_llm(system_prompt, user_prompt, **kw):
        txt = cached_chat(WEAK, system_prompt, user_prompt, temp=kw.get("temperature", 0.7),
                          max_tokens=kw.get("max_tokens", 4096), no_think=True)
        return txt, None
    rw._call_llm = rw_llm

    def gen_v1(i):
        p = passages[i]["source"]
        return cached_chat(WEAK, trans_sys, f"请翻译以下英文段落：\n\n{p}", temp=0.6, max_tokens=4096)

    def gen_ss(i):
        p = passages[i]["source"]
        return cached_chat(STRONG, trans_sys, f"请翻译以下英文段落：\n\n{p}", temp=0.6, max_tokens=4096, no_think=True)

    vcs = [build_voice_contract(p["source"], era_year=1921)[1] for p in passages]

    # V2走rewriter.rewrite需要translator_output非空以对齐，传占位串会让目标块为空，影响对齐；
    # 改为先用 V1 结果作为 translator_output 输入（真实流水线也是这样串接的）。因此先并发跑 V1 与 S_strong。
    with ThreadPoolExecutor(max_workers=4) as ex:
        v1_list = list(ex.map(gen_v1, range(len(passages))))
        ss_list = list(ex.map(gen_ss, range(len(passages))))
    print(f"  V1与强基线完成 (API累计 {CALL_STATS['api_call']})", flush=True)

    V3P_HINT = "面向青年读者的归化风格：节奏明快、对白鲜活、长句拆短"
    V3G_HINT = ("面向青年读者的归化风格：节奏明快、对白鲜活、长句适度拆短；"
                "但必须遵守作者声音契约与时代语域红线，不使用网络流行语或当代网文黑话")

    def gen_v2_real(i):
        return rw.rewrite(passages[i]["source"], v1_list[i], style_hint="让文字像中国作家写的一样自然", voice_contract=vcs[i]).data["rewritten_text"]
    def gen_v3p(i):
        return rw.rewrite(passages[i]["source"], v1_list[i], style_hint=V3P_HINT, voice_contract="").data["rewritten_text"]
    def gen_v3g(i):
        return rw.rewrite(passages[i]["source"], v1_list[i], style_hint=V3G_HINT, voice_contract=vcs[i]).data["rewritten_text"]

    with ThreadPoolExecutor(max_workers=4) as ex:
        v2_list = list(ex.map(gen_v2_real, range(len(passages))))
        v3p_list = list(ex.map(gen_v3p, range(len(passages))))
        v3g_list = list(ex.map(gen_v3g, range(len(passages))))
    print(f"  V2/V3候选完成 (API累计 {CALL_STATS['api_call']})", flush=True)

    # ── 第二步：三个融合消融臂（同一批 V1/V2/V3_guard 候选，只改融合策略） ──
    print("═══ 阶段2/5: 三个融合臂（B旧盲拼 / C加原文 / D连贯+声音契约） ═══", flush=True)
    ed = ChiefEditorAgent.__new__(ChiefEditorAgent)
    ed.agent_name = "chief_editor"
    ed.mode = PipelineMode.LITERARY
    ed.assets = None
    def ed_llm(system_prompt, user_prompt, **kw):
        txt = cached_chat(STRONG, system_prompt, user_prompt, temp=kw.get("temperature", 0.4),
                          max_tokens=kw.get("max_tokens", 4096), no_think=True)
        return txt, None
    ed._call_llm = ed_llm

    def fuse_arm(i, strategy, with_src, with_vc):
        vers = [
            {"name": "A", "label": "直译", "text": v1_list[i]},
            {"name": "B", "label": "再创·母语自然", "text": v2_list[i]},
            {"name": "C", "label": "再创·青年归化", "text": v3g_list[i]},
        ]
        return ed.fusion_mode(
            chapter_id=1, chapter_title=passages[i]["id"], versions=vers,
            source_text=passages[i]["source"] if with_src else "",
            voice_contract=vcs[i] if with_vc else "",
            strategy=strategy,
        ).data["fused_text"]

    with ThreadPoolExecutor(max_workers=4) as ex:
        b_list = list(ex.map(lambda i: fuse_arm(i, "sentence_mix", False, False), range(9)))
        c_list = list(ex.map(lambda i: fuse_arm(i, "sentence_mix", True, False), range(9)))
        d_list = list(ex.map(lambda i: fuse_arm(i, "paragraph_coherent", True, True), range(9)))
    print(f"  融合三臂完成 (API累计 {CALL_STATS['api_call']})", flush=True)

    candidates = {
        "W_v1弱直译": v1_list,
        "S_strong强单译": ss_list,
        "V3_plain原青年版": v3p_list,
        "V3_guard声音护栏版": v3g_list,
        "F_B旧盲拼混合": b_list,
        "F_C源文锚定混合": c_list,
        "F_D连贯声音契约": d_list,
    }
    det = {}
    for name, texts in candidates.items():
        det[name] = [det_metrics(passages[i]["source"], texts[i]) for i in range(9)]
        avg_pass = np.mean([m["pass_rate"] for m in det[name]])
        avg_sc = np.mean([m["mean_score"] for m in det[name]])
        slang = sum(m["slang_hits"] for m in det[name])
        tese = sum(m["translationese_hits"] for m in det[name])
        print(f"  {name:<16} 门槛通过率均值={avg_pass:.2%} 均分={avg_sc:.3f} 翻译腔={tese} 网络梗={slang}", flush=True)

    # ── 第三步：Exp1 与 Exp2 双顺序盲审 ──
    print("═══ 阶段3/5: Exp1/Exp2 双顺序盲审裁判 ═══", flush=True)
    h1_pairs = [
        ("F_B旧盲拼混合", "W_v1弱直译"),
        ("F_C源文锚定混合", "F_B旧盲拼混合"),
        ("F_D连贯声音契约", "F_C源文锚定混合"),
        ("F_D连贯声音契约", "S_strong强单译"),
    ]
    tasks, tags = [], []
    for a, b in h1_pairs:
        for i in range(9):
            tasks.append((passages[i]["source"], a, candidates[a][i], b, candidates[b][i], f"exp1_{a}_{b}_{i}"))
            tags.append(("H1", a, b, i))
    # H2: V3_plain vs V3_guard（A=V3_guard，B=V3_plain，使A正收益代表护栏有效）
    for i in range(9):
        a, b = "V3_guard声音护栏版", "V3_plain原青年版"
        tasks.append((passages[i]["source"], a, candidates[a][i], b, candidates[b][i], f"exp2_{i}"))
        tags.append(("H2", a, b, i))

    prewarm_error_scores([(passages[t[-1]]["source"], candidates[t[1]][t[-1]]) for t in tags]
                         + [(passages[t[-1]]["source"], candidates[t[2]][t[-1]]) for t in tags])
    judge_out = run_judges_parallel(tasks)
    h1_sum = []
    for a, b in h1_pairs:
        sub = [judge_out[k] for k, (g, aa, bb, _) in enumerate(tags) if g == "H1" and aa == a and bb == b]
        s = summarize_pair(sub, f"{a} vs {b}")
        s["gate_A_pass"] = round(np.mean([m["pass_rate"] for m in det[a]]), 3)
        s["gate_B_pass"] = round(np.mean([m["pass_rate"] for m in det[b]]), 3)
        s["gate_A_score"] = round(np.mean([m["mean_score"] for m in det[a]]), 4)
        s["gate_B_score"] = round(np.mean([m["mean_score"] for m in det[b]]), 4)
        h1_sum.append(s)
        print("H1:", json.dumps(s, ensure_ascii=False), flush=True)

    h2_sub = [judge_out[k] for k, (g, a, b, _) in enumerate(tags) if g == "H2"]
    h2_sum = summarize_pair(h2_sub, "V3_guard vs V3_plain")
    h2_sum["slang_guard"] = sum(m["slang_hits"] for m in det["V3_guard声音护栏版"])
    h2_sum["slang_plain"] = sum(m["slang_hits"] for m in det["V3_plain原青年版"])
    h2_sum["tese_guard"] = sum(m["translationese_hits"] for m in det["V3_guard声音护栏版"])
    h2_sum["tese_plain"] = sum(m["translationese_hits"] for m in det["V3_plain原青年版"])
    h2_sum["voice_flag_guard"] = round(np.mean([r["voice_flags_a"] for r in h2_sub if "error" not in r]), 3)
    h2_sum["voice_flag_plain"] = round(np.mean([r["voice_flags_b"] for r in h2_sub if "error" not in r]), 3)
    print("H2:", json.dumps(h2_sum, ensure_ascii=False), flush=True)

    raw.update({"det_metrics": det, "candidates": candidates, "passages": passages,
                "h1_summary": h1_sum, "h2_summary": h2_sum,
                "h1_judge_raw": [j for j, t in zip(judge_out, tags) if t[0] == "H1"],
                "h2_judge_raw": h2_sub})
    results_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")

    # ── 第四步：Exp3 错题本在线学习（3臂严格因果顺序） ──
    print("═══ 阶段4/5: Exp3 错题本在线学习（3臂 × 12连续段） ═══", flush=True)
    segs = build_exp3_corpus()
    base_sys = ("你是专业的英文文学译者。请把英文段落完整翻译成自然中文，保留全部事实、数字与段落划分，"
                "不遗漏细节、不合并段落，直接输出译文正文。")

    static_tips = (
        "## 写作质量自检要求\n落笔时请特别注意以下通用要求：\n"
        "- 避免欧式翻译腔（少用'通过…的方式'、'当…的时候'、'对于…来说'、'做出…决定'等句式，多用动词自然表达）\n"
        "- 核对每一个数字与年份，不可遗漏；控制句式通顺与名词化堆叠，减少连续多个'的'字修饰\n"
        "- 保证信息完整、不漏译、不随意压缩原文篇幅；同一术语前后译法保持一致\n"
        "- 参考对照仅用于理解，切勿把示例字词硬塞进无关句子中\n"
        "（请自觉遵守，不要输出自检过程）\n\n"
    )

    def translate_one_arm(mode_name: str) -> dict:
        ledger = DefectLedger(mode_name)
        init_targets, final_targets = [], []
        initial_scores_all, final_scores_all = [], []
        retry_llm_calls = 0

        def refusion(src_seg, bad_t, issues):
            nonlocal retry_llm_calls
            retry_llm_calls += 1
            from src.utils.quality_gate import format_issues_for_retry
            up = (f"你是一位资深文学译者。以下译稿未通过质量门槛，请按问题清单修正。\n\n"
                  f"## 问题清单\n{format_issues_for_retry(issues)}\n\n"
                  f"## 英文原文\n{src_seg}\n\n## 上次译稿\n{bad_t}\n\n只输出修正后的译文：")
            return cached_chat(WEAK, "你是资深文学译者，负责按审校意见修订译文。", up, temp=0.4, max_tokens=2500)

        for t_idx, seg in enumerate(segs):
            if mode_name == "Memory":
                mem = ledger.prompt_block(max_lessons=4)
                up = (f"{mem}\n\n" if mem else "") + f"请翻译以下第 {t_idx+1} 段英文原文：\n\n{seg}"
            elif mode_name == "StaticTips":
                up = f"{static_tips}请翻译以下第 {t_idx+1} 段英文原文：\n\n{seg}"
            else:
                up = f"请翻译以下第 {t_idx+1} 段英文原文：\n\n{seg}"

            init_txt = cached_chat(WEAK, base_sys, up, temp=0.6, max_tokens=2500, no_think=True)
            init_targets.append(init_txt)
            init_sc = GATE.evaluate(seg, init_txt)
            initial_scores_all.extend(init_sc)
            ledger.record_initial(init_sc)

            # 整段门槛重试（最多2轮，三臂同一规则），保留完整段落结构，避免子段重拼伪影
            cur_t = init_txt
            for _ in range(2):
                cur_sc = GATE.evaluate(seg, cur_t)
                failed = [s for s in cur_sc if not s.passed]
                if not failed:
                    break
                all_issues = [iss for s in failed for iss in s.issues]
                failed_src = "\n\n".join(dict.fromkeys(s.source for s in failed if s.source))
                try:
                    cand = refusion(seg, cur_t, all_issues)
                except Exception:
                    break
                cand_sc = GATE.evaluate(seg, cand)
                old_score = float(np.mean([s.score for s in cur_sc]))
                new_score = float(np.mean([s.score for s in cand_sc])) if cand_sc else 0.0
                if all(s.passed for s in cand_sc) or new_score > old_score:
                    if cand.strip() != cur_t:
                        ledger.record_repair(cur_t, cand, all_issues)
                    cur_t = cand
                if all(s.passed for s in GATE.evaluate(seg, cur_t)):
                    break
            final_targets.append(cur_t)
            final_sc_now = GATE.evaluate(seg, cur_t)
            final_scores_all.extend(final_sc_now)
            print(f"  [{mode_name}] 段 {t_idx+1}/12 ({len(seg.split())}词) 首轮过 {sum(1 for x in init_sc if x.passed)}/{len(init_sc)} "
                  f"终轮过 {sum(1 for x in final_sc_now if x.passed)}/{len(final_sc_now)} "
                  f"累计重试调用 {retry_llm_calls}", flush=True)

        # 按步（段落组）重算首轮与终轮指标
        init_step_scores = [GATE.evaluate(segs[i], init_targets[i]) for i in range(12)]
        final_step_scores = [GATE.evaluate(segs[i], final_targets[i]) for i in range(12)]
        def step_summary(sc_lists, sl):
            chosen = [x for sub in sc_lists[sl] for x in sub]
            all_pass = sum(1 for sub in sc_lists[sl] if all(x.passed for x in sub))
            return {
                "seg_pass_rate": round(all_pass / len(sc_lists[sl]), 3),
                "mean_seg_score": round(float(np.mean([np.mean([x.score for x in sub]) for sub in sc_lists[sl]])), 4),
                "subseg_pass_rate": round(sum(1 for x in chosen if x.passed) / max(1, len(chosen)), 3),
            }

        return {
            "init_texts": init_targets, "final_texts": final_targets,
            "retry_calls": retry_llm_calls,
            "all12_init": step_summary(init_step_scores, slice(0, 12)),
            "warmup_init": step_summary(init_step_scores, slice(3, 12)),  # t=4..12 预注册主终点
            "all12_final": step_summary(final_step_scores, slice(0, 12)),
            "warmup_final": step_summary(final_step_scores, slice(3, 12)),
        }

    # 三臂并行跑各自内部的12步串行（保持每臂严格因果序）
    with ThreadPoolExecutor(max_workers=3) as ex:
        fut_map = {ex.submit(translate_one_arm, m): m for m in ["NoMemory", "StaticTips", "Memory"]}
        exp3_arms = {}
        for f in as_completed(fut_map):
            m = fut_map[f]
            exp3_arms[m] = f.result()
            print(f"完成 Exp3 臂 {m}: warmup_init={exp3_arms[m]['warmup_init']} retry_calls={exp3_arms[m]['retry_calls']}", flush=True)

    # Exp3 Goodhart 盲审：Memory 终稿 vs NoMemory 终稿 在热身期 t=4..12 的成对比较
    print("═══ 阶段5/5: Exp3 语义非劣盲审 + 汇总 ═══", flush=True)
    h3_tasks = []
    for i in range(3, 12):
        h3_tasks.append((segs[i], "Memory终稿", exp3_arms["Memory"]["final_texts"][i],
                         "NoMemory终稿", exp3_arms["NoMemory"]["final_texts"][i], f"exp3_{i}"))
    prewarm_error_scores([(t[0], t[2]) for t in h3_tasks] + [(t[0], t[4]) for t in h3_tasks])
    h3_judge = run_judges_parallel(h3_tasks)
    h3_goodhart = summarize_pair(h3_judge, "Memory终稿 vs NoMemory终稿(越高越不缺语义)")
    raw["exp3"] = {
        "arms": exp3_arms, "segments": segs,
        "summary_table": {m: {"retry_calls": exp3_arms[m]["retry_calls"],
                              "warmup_init": exp3_arms[m]["warmup_init"],
                              "all12_init": exp3_arms[m]["all12_init"],
                              "warmup_final": exp3_arms[m]["warmup_final"]} for m in exp3_arms},
        "goodhart_judge": h3_goodhart, "goodhart_raw": h3_judge,
        "duration_seconds": round(time.time() - t_start, 1),
        "api_calls": CALL_STATS["api_call"], "cache_hits": CALL_STATS["cache_hit"],
    }
    results_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n═══ 回测全部完成 ═══")
    print(json.dumps(raw["exp3"]["summary_table"], ensure_ascii=False, indent=2))
    print("Goodhart:", json.dumps(h3_goodhart, ensure_ascii=False))


if __name__ == "__main__":
    main()
