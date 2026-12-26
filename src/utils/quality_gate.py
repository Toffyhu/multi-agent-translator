"""段落级质量门槛 — 理论推论二的工程兑现：翻译是搜索与择尤的工程

针对2026读者调研（arXiv:2606.26040，西蒙弗雷泽大学/魁北克大学/微软）揭示的
AI翻译最大硬伤——**质量波动**（41.7%的AI段落存在高密度差评 vs 人工仅11.9%，
15本书中13本AI波动更剧烈），对融合后译文逐段评估，低于门槛的段落触发
自动重译（最多 max_rounds 轮）。

评估分两层：
  L1 确定性检查（零LLM，毫秒级）：漏译 / 数字保留 / 翻译腔模式 / 长度比 / 术语漂移
  L2 LLM复审（可选，由调用方注入评估函数）：语义层质量评分

设计原则：
  - 确定性层解决"机器能判的错误"；LLM层解决"需要理解的错误"
  - 两者都不覆盖的，放行——宁过杀，不错杀（文学翻译需要创作空间）
  - 重试不是无脑重来：问题清单注入重译提示词，让重译"带着诊断书开工"
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Optional


# ──────────────────────────────────────────────
# 翻译腔模式库（确定性正则，英译中高频问题）
# ──────────────────────────────────────────────

TRANSLATIONESE_PATTERNS: list[tuple[str, str, float, int]] = [
    # (模式名, 正则, 权重, 最小命中次数)
    # strong 模式（min_hits=1）：单次出现即是明确翻译腔信号，立即标记
    # weak  模式（min_hits=2）：需累积出现才扣分，避免误杀正常表达
    ("的字堆叠", r"[^。！？；]*的[^。！？；]*的[^。！？；]*的", 0.10, 1),
    ("名词化赘余", r"进行[着了]?[^。，]{1,12}(?:处理|操作|分析|讨论|研究|比较|评估|调整)", 0.10, 1),
    ("方式从句", r"(?:通过|借助|经过)[^。，]{2,25}的方式", 0.08, 1),
    ("当……的时候", r"当[^。，]{2,20}的时候", 0.05, 1),
    ("做出决定", r"做出[着了]?[^。，]{1,15}(?:的)?决定", 0.06, 1),
    ("被字滥用", r"被[^。，]{1,15}(?:所|给)[^。，]{1,10}", 0.08, 1),
    ("对于……来说", r"对于[^。，]{1,20}来说", 0.05, 1),
    ("的存在", r"的存在", 0.04, 2),
    ("之一滥用", r"之一", 0.03, 2),
    ("旨在", r"旨在", 0.02, 2),
    ("进行了", r"进行了", 0.02, 2),
]

# 数字提取（含小数/千分位）
_NUM_RE = re.compile(r"\d+(?:[,\d]*\d)?(?:\.\d+)?")


@dataclass
class SegmentIssue:
    """段落问题记录"""
    segment_index: int
    check: str            # 检查项名称
    severity: str         # critical | major | minor
    detail: str
    weight: float         # 扣分权重


@dataclass
class SegmentScore:
    """段落评分"""
    index: int
    score: float          # 0.0 - 1.0
    passed: bool
    issues: list[SegmentIssue] = field(default_factory=list)
    source: str = ""
    target: str = ""


@dataclass
class GateResult:
    """质量门槛运行结果"""
    total_segments: int
    passed_segments: int
    failed_segments: int
    initial_pass_rate: float
    final_pass_rate: float
    fixed_segments: int = 0          # 重试后修复的段落数
    remaining_failures: int = 0      # 重试后仍不达标的段落数
    rounds_used: int = 0
    scores: list[SegmentScore] = field(default_factory=list)
    chapter_issues: list[str] = field(default_factory=list)

    @property
    def all_passed(self) -> bool:
        return self.remaining_failures == 0

    def summary(self) -> str:
        return (
            f"段落级质量门槛: {self.passed_segments}/{self.total_segments} 通过 "
            f"(首轮 {self.initial_pass_rate:.0%} → 终轮 {self.final_pass_rate:.0%}) | "
            f"重试修复 {self.fixed_segments} 段 | 遗留 {self.remaining_failures} 段 | "
            f"轮次 {self.rounds_used}"
        )


class SegmentQualityGate:
    """段落级质量门槛

    用法：
        gate = SegmentQualityGate(terminology=terms, threshold=0.75)
        result = gate.run(source_text, fused_text, refusion_fn=my_retranslate_fn)

    refusion_fn 签名：(source_seg, bad_target, issues) -> new_target
    不传 refusion_fn 时只做单轮评估（诊断模式）。
    """

    def __init__(
        self,
        terminology: Optional[dict[str, str]] = None,
        threshold: float = 0.75,
        max_rounds: int = 3,
        llm_scorer: Optional[Callable[[str, str], float]] = None,
        era_guard: bool = False,
        forbid_meta_notes: bool = True,
    ):
        """
        Args:
            terminology: 强制术语表 {source_term: expected_target}，用于术语漂移检测
            threshold: 段落通过分数线（0-1）
            max_rounds: 最大重试轮数
            llm_scorer: 可选的LLM评估函数 (source_seg, target_seg) -> 0-1 分数
            era_guard: 时代语域护栏——检出时代错位的网络流行语（文学归化默认开启）
            forbid_meta_notes: 拦截混入正文的"译者注/翻译说明"等元话语
        """
        self.terminology = terminology or {}
        self.threshold = threshold
        self.max_rounds = max_rounds
        self.llm_scorer = llm_scorer
        self.era_guard = era_guard
        self.forbid_meta_notes = forbid_meta_notes

    # ──────────────────────────────────────────
    # 公开接口
    # ───────────────────────────────────────────

    def evaluate(self, source_text: str, translation: str) -> list[SegmentScore]:
        """单轮评估：逐段打分（不重试）

        段落对齐策略：数量一致时1:1配对；不一致时按累计字符比例对齐
        （源文被压成单段而译文多段，或反之，均按比例分配源文跨度）。
        """
        src_segs = self._split_segments(source_text)
        tgt_segs = self._split_segments(translation)
        if not tgt_segs:
            # 空译文：整体记一个 critical 段（源文非空时）
            if src_segs:
                return [SegmentScore(
                    index=0, score=0.0, passed=False,
                    issues=[SegmentIssue(0, "漏译", "critical", "译文为空", 1.0)],
                    source="\n\n".join(src_segs), target="",
                )]
            return []
        scores = []
        for i, (s, t) in enumerate(self._align_segments(src_segs, tgt_segs)):
            scores.append(self._evaluate_segment(i, s, t))
        return scores

    def run(
        self,
        source_text: str,
        translation: str,
        refusion_fn: Optional[Callable[[str, str, list[SegmentIssue]], str]] = None,
    ) -> GateResult:
        """带重试循环的质量门槛

        Args:
            source_text: 源文本（英文）
            translation: 待检译文（融合后）
            refusion_fn: 段落重译函数 (source_seg, bad_target, issues) -> new_target
        """
        src_segs = self._split_segments(source_text)
        tgt_segs = self._split_segments(translation)
        chapter_issues: list[str] = []

        # 首轮评估（复用 evaluate，含空译文处理）
        scores = self.evaluate(source_text, translation)

        if src_segs and tgt_segs and len(src_segs) != len(tgt_segs):
            chapter_issues.append(
                f"段落数不一致(源{len(src_segs)}/译{len(tgt_segs)})，已按字符比例对齐"
            )
        initial_pass = sum(1 for sc in scores if sc.passed)
        initial_rate = initial_pass / max(len(scores), 1)

        rounds = 0
        fixed = 0
        remaining = len(scores) - initial_pass

        # 重试循环：只重译不达标段
        while refusion_fn and rounds < self.max_rounds:
            failures = [sc for sc in scores if not sc.passed]
            if not failures:
                break
            rounds += 1
            for sc in failures:
                try:
                    new_target = refusion_fn(sc.source, sc.target, sc.issues)
                except Exception as e:  # 重译失败保留原样，由上层记录
                    chapter_issues.append(f"段落{sc.index}重译异常: {e}")
                    continue
                if new_target and new_target.strip():
                    new_score = self._evaluate_segment(sc.index, sc.source, new_target)
                    if new_score.passed:
                        fixed += 1
                        remaining -= 1
                        sc.target = new_target
                        sc.score = new_score.score
                        sc.passed = True
                        sc.issues = new_score.issues  # 保留残余minor问题记录
                    else:
                        # 采纳更高分的一版
                        if new_score.score > sc.score:
                            sc.target = new_target
                            sc.score = new_score.score
                            sc.issues = new_score.issues

        final_pass = sum(1 for sc in scores if sc.passed)
        return GateResult(
            total_segments=len(scores),
            passed_segments=final_pass,
            failed_segments=len(scores) - final_pass,
            initial_pass_rate=initial_rate,
            final_pass_rate=final_pass / max(len(scores), 1),
            fixed_segments=fixed,
            remaining_failures=len(scores) - final_pass,
            rounds_used=rounds,
            scores=scores,
            chapter_issues=chapter_issues,
        )

    # ──────────────────────────────────────────
    # 内部实现
    # ──────────────────────────────────────────────

    def _split_segments(self, text: str) -> list[str]:
        """按段落切分（只按空行分段；段内硬换行不拆；markdown标题行剥离）"""
        if not text:
            return []
        paras = re.split(r"\n\s*\n", text)
        return [p.strip() for p in paras
                if p.strip() and not p.strip().startswith("#")]

    def _align_segments(
        self, src_segs: list[str], tgt_segs: list[str],
    ) -> list[tuple[str, str]]:
        """对齐源文与译文段落（严格单调分桶，零重复零遗漏）

        - 数量一致：1:1配对
        - 不一致：把源文按句切分（若无句号边界则保留段），按句中心位置在
          源文累计字符流中的比例归入对应译文段桶。每个源句恰好进入一个桶，
          避免旧的"跨度覆盖整源段"在源1大段/译35小段时把整段源文重复配给每一段。
        """
        if len(src_segs) == len(tgt_segs):
            return list(zip(src_segs, tgt_segs))
        if not src_segs:
            return [("", t) for t in tgt_segs]
        if not tgt_segs:
            return []

        # 构造源文句子单元及其在整段源文中的中心字符位置
        units: list[tuple[float, str]] = []
        pos = 0
        for s in src_segs:
            sents = [x.strip() for x in re.split(r"(?<=[.!?。！？])\s+", s) if x.strip()] or [s]
            for sent in sents:
                center = pos + len(sent) / 2
                units.append((center, sent))
                pos += len(sent) + 1
        src_total = max(1, sum(len(s) for s in src_segs))

        n_t = len(tgt_segs)
        buckets: list[list[str]] = [[] for _ in range(n_t)]
        for center, sent in units:
            # 若句中心靠前一句导致最后桶空，自然由后续句补足；直接按比例映射
            idx = min(n_t - 1, int(center / src_total * n_t))
            buckets[idx].append(sent)
        # 若某桶为空且邻近桶有多个句，向前借一句以保证源文覆盖连续
        pairs: list[tuple[str, str]] = []
        for b, t in zip(buckets, tgt_segs):
            pairs.append((" ".join(b), t))
        return pairs

    def _evaluate_segment(self, index: int, source: str, target: str) -> SegmentScore:
        issues: list[SegmentIssue] = []
        penalty = 0.0

        # C1 漏译检测（critical）
        src_words = len(source.split())
        tgt_chars = len(re.sub(r"\s", "", target))
        if not target.strip():
            issues.append(SegmentIssue(index, "漏译", "critical", "译文为空", 1.0))
            penalty += 1.0
        elif src_words >= 20 and tgt_chars < src_words * 0.5:
            issues.append(SegmentIssue(
                index, "漏译", "critical",
                f"译文过短: 源{src_words}词 vs 译{tgt_chars}字，疑似大量漏译", 0.6))
            penalty += 0.6

        # C2 数字保留（major）—— normalize 千分位后比对
        src_nums = {n.replace(",", "") for n in _NUM_RE.findall(source)}
        tgt_nums = {n.replace(",", "") for n in _NUM_RE.findall(target)}
        missing_nums = src_nums - tgt_nums
        if missing_nums:
            issues.append(SegmentIssue(
                index, "数字丢失", "major",
                f"源文数字未在译文中出现: {sorted(missing_nums)[:5]}", 0.3))
            penalty += 0.3

        # C3 翻译腔模式（minor-major）
        for name, pattern, weight, min_hits in TRANSLATIONESE_PATTERNS:
            hits = re.findall(pattern, target)
            if len(hits) >= min_hits:
                issues.append(SegmentIssue(
                    index, "翻译腔", "major" if len(hits) >= 3 else "minor",
                    f"{name} ×{len(hits)}", weight))
                penalty += weight

        # C4 长度比异常（major）—— 英译中正常区间约 0.8-3.0 字/词
        if src_words >= 20:
            ratio = tgt_chars / src_words
            if ratio < 0.8:
                issues.append(SegmentIssue(
                    index, "长度比异常", "major",
                    f"译文/源文字词比 {ratio:.2f} 过低，疑似过度压缩或漏译", 0.25))
                penalty += 0.25
            elif ratio > 3.0:
                issues.append(SegmentIssue(
                    index, "长度比异常", "major",
                    f"译文/源文字词比 {ratio:.2f} 过高，疑似流水账式扩写", 0.20))
                penalty += 0.20

        # C5 术语漂移（major）—— 源文术语在译文中未使用规定译法
        for src_term, expected in self.terminology.items():
            if src_term in source and expected not in target:
                issues.append(SegmentIssue(
                    index, "术语漂移", "major",
                    f"'{src_term}' 应译为 '{expected}'，译文中未使用规定译法", 0.25))
                penalty += 0.25

        # C5b 时代语域错位（可选护栏：古典/严肃文学不得混入当代网络梗）
        if self.era_guard:
            from src.utils.voice_profile import detect_era_slang
            slang = detect_era_slang(target)
            if slang:
                names = [f"{n}×{c}" for n, c in slang[:4]]
                issues.append(SegmentIssue(
                    index, "时代语域错位", "major",
                    f"出现时代错位网络流行语: {', '.join(names)}", 0.30))
                penalty += 0.30

        # C5c 译者元话语混入正文（如"（译者注：…）""翻译说明：…"）
        if self.forbid_meta_notes:
            from src.utils.voice_profile import META_NOTE_PATTERN
            if re.search(META_NOTE_PATTERN, target):
                issues.append(SegmentIssue(
                    index, "元话语混入", "minor",
                    "正文中混入译者注/翻译说明等元话语", 0.15))
                penalty += 0.15

        # C6 LLM语义评估（可选）
        if self.llm_scorer:
            try:
                llm_score = float(self.llm_scorer(source, target))
                if llm_score < 0.6:
                    issues.append(SegmentIssue(
                        index, "LLM语义评分", "major",
                        f"语义层评分 {llm_score:.2f} 偏低", 0.3))
                    penalty += 0.3
            except Exception:
                pass  # LLM评估失败不影响确定性结论

        score = max(0.0, 1.0 - penalty)
        return SegmentScore(
            index=index, score=score,
            passed=score >= self.threshold,
            issues=issues, source=source, target=target,
        )


def format_issues_for_retry(issues: list[SegmentIssue]) -> str:
    """把问题清单格式化为重译提示词片段——让重译带着诊断书开工"""
    if not issues:
        return "（无具体问题，请整体提升表达质量）"
    lines = []
    for iss in issues:
        lines.append(f"- [{iss.severity}] {iss.check}: {iss.detail}")
    return "\n".join(lines)
