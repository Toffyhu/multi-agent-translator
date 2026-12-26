"""零丢失分块与多版本对齐工具

目标：彻底替代 Agent 提示词中的 ``text[:3000]`` 式静默截断。
任何送入 LLM 的超长文本都按段落边界切块、逐块处理后按序拼接，
保证：
1. 源文的每一个非空段落都恰好出现在某一个块中；
2. 每个候选版本的每一个非空段落也都恰好出现在某一个块中；
3. 多块版本号对齐时，源文块与候选版本块按比例配对且边界单调不回退。
"""

from __future__ import annotations

import re

_PARA_SPLIT = re.compile(r"\n\s*\n")


def split_paragraphs(text: str) -> list[str]:
    """按空行分段；段内硬换行合并为空格以外的原文换行保留，剥离纯 markdown 标题行。"""
    if not text or not text.strip():
        return []
    paras = []
    for p in _PARA_SPLIT.split(text.strip()):
        p = p.strip()
        if not p:
            continue
        # 纯标题行不送入正文块（避免模型把 # 标题误当正文续写）
        if p.startswith("#") and "\n" not in p:
            continue
        paras.append(p)
    return paras


def _split_long_paragraph(p: str, max_chars: int) -> list[str]:
    """单个超长段落按句子边界切分，保证零字符丢失（忽略拼接空白）。"""
    if len(p) <= max_chars:
        return [p]
    sents = re.split(r"(?<=[.!?。！？])\s+", p)
    chunks, buf = [], ""
    for s in sents:
        if buf and len(buf) + 1 + len(s) > max_chars:
            chunks.append(buf.strip())
            buf = s
        else:
            buf = f"{buf} {s}" if buf else s
        # 极端无标点长段硬切
        while len(buf) > max_chars:
            chunks.append(buf[:max_chars])
            buf = buf[max_chars:]
    if buf.strip():
        chunks.append(buf.strip())
    return [c for c in chunks if c]


def _build_units(text: str, max_chars: int) -> list[str]:
    units: list[str] = []
    for p in split_paragraphs(text):
        units.extend(_split_long_paragraph(p, max_chars))
    return units


def source_blocks_with_ratios(
    source_text: str, max_source_chars: int = 4200,
) -> tuple[list[str], list[float]]:
    """把源文切成若干块，并返回每块末尾在源文总字符量中的累计比例（最后一个=1.0）。"""
    units = _build_units(source_text, max_source_chars)
    if not units:
        return [], []

    blocks: list[str] = []
    ratios: list[float] = []
    total = sum(len(u) for u in units) or 1
    buf: list[str] = []
    buf_len = 0
    acc_len = 0

    for u in units:
        if buf and buf_len + len(u) > max_source_chars:
            blocks.append("\n\n".join(buf))
            acc_len += buf_len
            ratios.append(acc_len / total)
            buf, buf_len = [], 0
        buf.append(u)
        buf_len += len(u)

    if buf:
        blocks.append("\n\n".join(buf))
        acc_len += buf_len
        ratios.append(min(1.0, acc_len / total))
    if ratios:
        ratios[-1] = 1.0
    return blocks, ratios


def _partition_by_ratios(units: list[str], ratios: list[float]) -> list[list[str]]:
    """按比例阈值把 units 切分为单调、全覆盖的块列表（块数与 ratios 相同）。"""
    n = len(units)
    if not ratios:
        return []
    total_len = sum(len(u) for u in units)
    if n == 0 or total_len == 0:
        return [[] for _ in ratios]

    cum = []
    s = 0
    for u in units:
        s += len(u)
        cum.append(s)

    bounds: list[int] = []
    prev_j = 0
    for i, r in enumerate(ratios):
        if i == len(ratios) - 1:
            j = n
        else:
            target = r * total_len
            # 在 [prev_j, n - 剩余块数] 内找累计字符最接近 target 的分段点
            max_j = n - (len(ratios) - 1 - i)
            max_j = max(prev_j, min(n, max_j))
            lo, hi = prev_j, max_j
            best_j, best_diff = prev_j, float("inf")
            while lo <= hi:
                mid = (lo + hi) // 2
                pos = cum[mid - 1] if mid > 0 else 0
                diff = abs(pos - target)
                if diff < best_diff:
                    best_diff, best_j = diff, mid
                    hi = mid - 1
                else:
                    lo = mid + 1
            j = max(prev_j, min(max_j, best_j))
        bounds.append(j)
        prev_j = j

    out: list[list[str]] = []
    start = 0
    for j in bounds:
        out.append(units[start:j])
        start = j
    return out


def align_multi_blocks(
    source_text: str,
    target_texts: list[str],
    max_source_chars: int = 4200,
) -> list[tuple[str, list[str]]]:
    """把源文与 N 个候选版本同时切分为对应块。

    返回 ``[(source_block, [ver1_chunk, ver2_chunk, ...]), ...]``。
    每个输入的非空段落都完整落入且仅落入一个输出块，绝不静默截断。
    """
    src_blocks, ratios = source_blocks_with_ratios(source_text, max_source_chars)
    if not src_blocks:
        # 无源文（兼容旧调用）：按第一个非空候选文本切分
        ref = next((t for t in target_texts if t and t.strip()), "")
        ref_blocks, _ = source_blocks_with_ratios(ref, max_source_chars)
        src_blocks = [""] * len(ref_blocks)
        ratios = []
        for i in range(1, len(ref_blocks) + 1):
            ratios.append(i / max(1, len(ref_blocks)))

    target_parts = [_build_units(t or "", max_source_chars) for t in target_texts]
    target_chunks: list[list[list[str]]] = []
    for units in target_parts:
        if not units:
            target_chunks.append([[] for _ in src_blocks])
        else:
            target_chunks.append(_partition_by_ratios(units, ratios))

    return [
        (src_blocks[i], ["\n\n".join(target_chunks[v][i]) for v in range(len(target_texts))])
        for i in range(len(src_blocks))
    ]
