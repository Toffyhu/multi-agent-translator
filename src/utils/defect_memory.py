"""跨章错题本（Defect Memory / 负向知识账本）

与既有工作的区别：
- DELTA（ICLR 2025）/ Agentic AI Translate（2026.5）记录的是"正向记忆"：
  专有名词账、剧情摘要、上下文句对——回答"这本书讲什么、词怎么译"。
- TACTIC（2025）/ CHORUS（2026.2）在单次任务内做路由与反馈，错题不跨章持久化。
- 本模块记录"负向知识"：这本书/这个译者在质量门槛里反复犯过什么错、
  后来改成了什么样，并把高频错题与真实"病句→改后句"配对注入后续章节的
  翻译/修订单元，零微调、零额外 LLM 调用地实现"越翻越像这本书的译者"。

防污染设计：
- 只注入规则方向与极简对照片段，并明确提示"不要把例句字词搬进无关语境"；
- 只从前序已完成章节学习（严格因果，不读未来文本，无信息泄漏）。
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Optional

from src.utils.quality_gate import SegmentIssue, SegmentScore, TRANSLATIONESE_PATTERNS

_PAT_BY_NAME = {name: re.compile(pat) for name, pat, _w, _m in TRANSLATIONESE_PATTERNS}


def _issue_key(iss: SegmentIssue) -> str:
    if iss.check == "翻译腔":
        name = re.sub(r"\s*×\d+.*$", "", iss.detail).strip()
        return f"翻译腔·{name}"
    return iss.check


def _sentences_zh(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[。！？])", text or "") if s.strip()]


def _find_offending_sentence(target: str, issue: SegmentIssue) -> str:
    sents = _sentences_zh(target)
    key = _issue_key(issue)
    if key.startswith("翻译腔·"):
        name = key.split("·", 1)[1]
        pat = _PAT_BY_NAME.get(name)
        if pat:
            for s in sents:
                if pat.search(s):
                    return s
    if issue.check == "数字丢失":
        m = re.search(r"丢失[:：]?\s*(.+)$", issue.detail)
        nums = re.findall(r"[\d.]+", issue.detail)
        for s in sents:
            # 找周围句子优先；找不到退回首句
            if any(n in s for n in nums[:1]):
                return s
    return sents[0] if sents else target[:50]


class DefectLedger:
    """按书记录质量门槛错题与修复对照的持久化账本。"""

    def __init__(self, book_id: str = "default"):
        self.book_id = book_id
        self.counts: Counter = Counter()
        self.examples: dict[str, list[dict]] = {}
        self.segments_seen = 0
        self.initial_failures = 0

    def record_initial(self, scores: list[SegmentScore]) -> None:
        """记录首轮（未经重试）段落评分，用于统计错误分布。"""
        for sc in scores:
            self.segments_seen += 1
            if not sc.passed:
                self.initial_failures += 1
            for iss in sc.issues:
                k = _issue_key(iss)
                self.counts[k] += 1

    def record_repair(self, bad_target: str, fixed_target: str, issues: list[SegmentIssue]) -> None:
        """从一次成功/更高分的修复中提炼 bad→good 对照（去重、限量）。"""
        for iss in issues:
            k = _issue_key(iss)
            # 检查修复后是否仍有同类翻译腔问题
            if k.startswith("翻译腔·"):
                name = k.split("·", 1)[1]
                pat = _PAT_BY_NAME.get(name)
                if pat and pat.search(fixed_target):
                    continue
            if iss.check == "数字丢失":
                nums = re.findall(r"\d+(?:\.\d+)?", iss.detail)
                # detail形如 "源文数字未在译文中出现: ['47']"
                still_missing = False
                for n in re.findall(r"'([\d.]+)'", iss.detail):
                    if n not in fixed_target:
                        still_missing = True
                        break
                if still_missing:
                    continue
            bad_s = _find_offending_sentence(bad_target, iss)
            good_s = self._match_fixed_sentence(bad_s, fixed_target)
            entry = {"bad": bad_s[:56], "good": good_s[:56]}
            bucket = self.examples.setdefault(k, [])
            if good_s and bad_s != good_s and not any(e["bad"] == entry["bad"] for e in bucket):
                bucket.append(entry)
                del bucket[3:]  # 每种错题最多留3个对照

    @staticmethod
    def _match_fixed_sentence(bad_s: str, fixed_target: str) -> str:
        import difflib
        good_sents = _sentences_zh(fixed_target)
        if not good_sents:
            return fixed_target[:56]
        best, best_r = "", -1.0
        # bad_s 清洗后与候选句相似度最高且不完全相同者
        bad_clean = re.sub(r"\W", "", bad_s)
        for gs in good_sents:
            r = difflib.SequenceMatcher(None, bad_clean, re.sub(r"\W", "", gs)).ratio()
            if r > best_r:
                best_r, best = r, gs
        return best

    def prompt_block(self, max_lessons: int = 4) -> str:
        """生成可注入后续翻译/重译提示词的负向知识清单。"""
        if not self.counts:
            return ""
        lines = []
        for k, cnt in self.counts.most_common(max_lessons):
            rule = self._rule_for(k)
            exs = self.examples.get(k, [])[:1]
            ex_text = ""
            if exs:
                ex_text = f" 参考对照（仅学改法、勿搬字词）：❌「{exs[0]['bad']}」→ ✅「{exs[0]['good']}」"
            lines.append(f"- 【高频复发 {cnt} 次】{k}：{rule}{ex_text}")
        return (
            "## 本书前序章节错题本（后续译文必须主动规避这些已发生过的错误）\n"
            "以下错误在前序章节反复出现。请在落笔时主动绕开，"
            "切勿为了规避而删改原意；参考对照只学修改方向，不得把例句词语生搬进无关句子：\n"
            + "\n".join(lines)
        )

    @staticmethod
    def _rule_for(k: str) -> str:
        if k.startswith("翻译腔·"):
            name = k.split("·", 1)[1]
            return f"减少'{name}'句式，改用自然中文语序与动词驱动表达"
        if k == "数字丢失":
            return "源文所有数字、年份、数量词必须逐一对照保留，不得遗漏或意译成约数"
        if k in ("漏译", "长度比异常"):
            return "逐句对应原文信息点，不压缩合并情节，不用概括代替细节"
        if k == "术语漂移":
            return "严格执行全书术语表，同一概念不得换用近义词"
        if k == "时代语域错位":
            return "禁用网络流行语/当代网文梗，用符合原著时代与人物身份的口语表达"
        return "复核原文语义与中文表达的自然度"

    def to_dict(self) -> dict:
        return {
            "book_id": self.book_id,
            "counts": dict(self.counts),
            "examples": self.examples,
            "segments_seen": self.segments_seen,
            "initial_failures": self.initial_failures,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "DefectLedger":
        obj = cls(d.get("book_id", "default"))
        obj.counts = Counter(d.get("counts", {}))
        obj.examples = d.get("examples", {}) or {}
        obj.segments_seen = d.get("segments_seen", 0)
        obj.initial_failures = d.get("initial_failures", 0)
        return obj

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "DefectLedger":
        p = Path(path)
        if not p.exists():
            return cls(p.stem)
        try:
            return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            return cls(p.stem)
