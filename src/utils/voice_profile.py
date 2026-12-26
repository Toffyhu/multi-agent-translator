"""作者声音画像与时代语域护栏（Voice & Era Guard）

差异化定位：
- SAMAS（arXiv:2602.19840）用小波包变换从源文词长序列提取风格频谱，驱动 Agent 动态路由；
  其特征不可直接解释，也不直接约束中文目标端的时代语域。
- 本模块计算可解释的句法节奏/对白/复沓指纹，并生成中文目标端的"声音契约"，
  同时提供确定性的时代错位网络语检测（供质量门槛使用）。

设计动机：归化的目标不是把一切文本磨平成当代网文腔，而是让当代读者顺畅地
读到"属于那个作者、那个年代"的声音。
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, asdict

# 高精度网络流行语/当代网文黑话（刻意避开"上头/内耗/拿捏"等古已有之的多义词，减少误杀）
INTERNET_SLANG_PATTERNS: list[tuple[str, str]] = [
    ("绝绝子", r"绝绝子"),
    ("yyds", r"[yY][yY][dD][sS]"),
    ("破防", r"破防[了啦]?"),
    ("内卷", r"内卷|卷死|卷王"),
    ("躺平", r"躺平"),
    ("emo", r"[eE][mM][oO][了啦呢]?"),
    ("芭比Q", r"芭比Q|芭比q"),
    ("整活", r"整活|狠活"),
    ("社死", r"社死"),
    ("拉满", r"拉满|值拉满"),
    ("真香", r"真香[定律警告]*"),
    ("人设", r"人设[崩塌崩了]*"),
    ("脑回路", r"脑回路"),
    ("开挂", r"开挂[了]?|金手指"),
    ("踩雷", r"踩雷|避雷"),
    ("吐槽", r"吐槽"),
    ("硬核", r"硬核"),
    ("出圈破圈", r"出圈|破圈"),
    ("刷屏", r"刷屏[了]?"),
    ("爆款", r"爆款"),
    ("流量密码", r"流量密码"),
    ("显眼包", r"显眼包"),
    ("搭子", r"饭搭子|搭子文化"),
    ("松弛感", r"松弛感"),
    ("情绪价值", r"情绪价值"),
    ("降维打击", r"降维打击"),
    ("双厨狂喜", r"双厨狂喜|梦幻联动"),
    ("磕到了", r"磕到了|嗑到了|嗑CP"),
]

# 译者元话语混入正文（继早期"括号说明歧义"指令后的专项防线）
META_NOTE_PATTERN = r"(?:译者注|译注[：:]|翻译说明|创作说明|重述说明|注[：:]\s*此处(?:译文|翻译))"

_ABBR = ("Mr.", "Mrs.", "Ms.", "Dr.", "St.", "Jr.", "Sr.", "Prof.", "Rev.", "Hon.", "vs.", "etc.", "e.g.", "i.e.")


@dataclass
class VoiceProfile:
    n_words: int
    n_sentences: int
    mean_sent_words: float
    median_sent_words: float
    cv_sent_words: float          # 句长方差系数（节奏起伏度）
    pct_short_le10: float         # ≤10词短句占比
    pct_long_ge35: float          # ≥35词长句占比
    dialogue_char_ratio: float    # 引号内字符占比（对白强度）
    and_per_100w: float           # 并列连词 and 频率（松散并联/口语叙事 vs 繁复从句）
    subord_per_100w: float        # 从属连词频率（句法复杂度代理）
    question_per_sent: float
    exclaim_per_sent: float
    type_token_ratio: float       # 词汇丰富度代理


def _split_sentences_en(text: str) -> list[str]:
    t = text
    for i, ab in enumerate(_ABBR):
        t = t.replace(ab, f"__ABBR{i}__")
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"“'(\[])", t.strip())
    out = []
    for p in parts:
        for i, ab in enumerate(_ABBR):
            p = p.replace(f"__ABBR{i}__", ab)
        if p.strip():
            out.append(p.strip())
    return out


def compute_voice_profile(source_text: str) -> VoiceProfile:
    """计算源文可解释风格指纹（零 LLM）。"""
    words = re.findall(r"[A-Za-z']+", source_text or "")
    sents = _split_sentences_en(source_text or "")
    n_sent = max(len(sents), 1)
    n_words = len(words)

    lens = []
    for s in sents:
        w = re.findall(r"[A-Za-z']+", s)
        lens.append(len(w))
    if not lens:
        lens = [0]
    mean_l = sum(lens) / len(lens)
    var_l = sum((x - mean_l) ** 2 for x in lens) / len(lens)
    sorted_l = sorted(lens)
    nl = len(lens)
    median_l = sorted_l[nl // 2] if nl % 2 else (sorted_l[nl // 2 - 1] + sorted_l[nl // 2]) / 2

    # 引号内对白字符数（英文双引号/弯引号成对匹配，取非空捕获组）
    quoted = 0
    for m in re.finditer(r'"([^"]{2,})"|“([^”]{2,})”', source_text or ""):
        quoted += len(m.group(1) or m.group(2) or "")

    low = (source_text or "").lower()
    and_cnt = len(re.findall(r"\band\b", low))
    sub_cnt = len(re.findall(r"\b(?:because|although|though|whereas|nevertheless|notwithstanding)\b|\bwhich\b", low))

    return VoiceProfile(
        n_words=n_words,
        n_sentences=len(sents),
        mean_sent_words=round(mean_l, 2),
        median_sent_words=round(median_l, 2),
        cv_sent_words=round(math.sqrt(var_l) / mean_l, 3) if mean_l > 0 else 0.0,
        pct_short_le10=round(sum(1 for x in lens if x <= 10) / len(lens), 3),
        pct_long_ge35=round(sum(1 for x in lens if x >= 35) / len(lens), 3),
        dialogue_char_ratio=round(quoted / max(1, len(source_text or "")), 3),
        and_per_100w=round(and_cnt * 100 / max(n_words, 1), 2),
        subord_per_100w=round(sub_cnt * 100 / max(n_words, 1), 2),
        question_per_sent=round((source_text or "").count("?") / n_sent, 3),
        exclaim_per_sent=round((source_text or "").count("!") / n_sent, 3),
        type_token_ratio=round(len(set(w.lower() for w in words)) / max(n_words, 1), 3),
    )


def detect_era_slang(target_text: str) -> list[tuple[str, int]]:
    """检测译文中时代错位的网络流行语，返回 [(名称, 命中次数)]。"""
    hits = []
    for name, pat in INTERNET_SLANG_PATTERNS:
        n = len(re.findall(pat, target_text or ""))
        if n:
            hits.append((name, n))
    return hits


def build_voice_contract(
    source_text: str,
    target_style: str = "",
    author: str = "",
    era_year: int | None = None,
) -> tuple[VoiceProfile, str]:
    """由源文指纹生成可注入生成/融合/门槛的中文声音契约。"""
    p = compute_voice_profile(source_text)

    # 节奏形态描述
    if p.mean_sent_words <= 15 and p.cv_sent_words >= 0.55:
        rhythm_desc = "以短句为骨、长短句交错，句长起伏明显；严禁把干脆短句全部并成绵延长句"
    elif p.mean_sent_words <= 15:
        rhythm_desc = "短句为主、节奏平直干净；保持利落断句，避免添加冗余连接词拉长句子"
    elif p.mean_sent_words >= 24:
        rhythm_desc = "多长句/层叠句、思辨铺陈较多；保留长句的递进与悬置感，只在超过70字气口不继时才拆句"
    else:
        rhythm_desc = "句长中等、张弛有度；保留长短交替，不统一切成整齐短句"

    dialogue_desc = (
        f"对白字符占比约 {p.dialogue_char_ratio:.0%}：对话是人物声音的核心，台词要口语自然，叙述部分不要抢戏"
        if p.dialogue_char_ratio >= 0.25
        else f"对白字符占比约 {p.dialogue_char_ratio:.0%}：以叙述者声音主导，不要给独白硬加现代对话腔"
    )

    style_line = f"既定风格要求：{target_style}\n" if target_style else ""
    author_line = f"作者/文本：{author}\n" if author else ""
    era_line = (
        f"原著年代背景：约公元 {era_year} 年。译文可让当代读者读得顺畅，"
        f"但人物的措辞、比喻和价值观口吻必须属于那个时代与社会阶层，不得穿越到当代互联网。\n"
        if era_year else
        "语域时代感：保持原著年代感，即使面向年轻读者做归化，也只能用自然当代白话，不得使用网络流行梗或网文黑话。\n"
    )

    contract = (
        f"{author_line}{style_line}【作者声音指纹（源文实测）】\n"
        f"- 平均句长 {p.mean_sent_words} 词（中位 {p.median_sent_words}），句长变异系数 {p.cv_sent_words}"
        f"（短句≤10词占 {p.pct_short_le10:.0%}，长句≥35词占 {p.pct_long_ge35:.0%}）\n"
        f"- 句法连接：并列 and 每百词 {p.and_per_100w} 次，从属连接每百词 {p.subord_per_100w} 次\n"
        f"- {dialogue_desc}\n\n"
        f"【目标端声音契约（所有版本与主编必须共同遵守）】\n"
        f"1. 节奏对齐：{rhythm_desc}。\n"
        f"2. 复沓与朴素感：作者有意重复的词、排比、口语重复必须保留其节奏力量，不要为了'显得高级'全部换成华丽成语或四字格。\n"
        f"3. 比喻与陌生化：原文新鲜或笨拙的比喻宁可保留异质感，也不要顺滑替换成熟知的俗套成语。\n"
        f"4. 时代语域红线：{era_line}   严禁出现：{', '.join(name for name, _ in INTERNET_SLANG_PATTERNS[:16])} 等网络流行语。\n"
        f"5. 纯粹正文：不得在译文中夹带（译者注）、翻译说明、创作心得或歧义解释括号。"
    )
    return p, contract
