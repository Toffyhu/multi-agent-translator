"""模型配置体检与真实探活（doctor）— 纯标准库实现

在正式跑书之前回答三件事：
1. 配置里引用的 provider / api_key_env 是否已在环境中就位；
2. 每个槽位指定的模型 ID 是否真实可用（避免 401 Key 封禁、400 模型名写错、429 欠费跑到一半才暴露）；
3. 跨厂商 fallback 与独立核查模型是否与主译拉开视角差异。
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

import yaml

from src.utils.model_slots import SLOT_DESCRIPTIONS, SLOT_TO_AGENTS, expand_slots_config

BALANCE_HINTS = ("余额", "欠费", "insufficient", "balance", "1113")


def load_expanded_config(path: str, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return expand_slots_config(raw, overrides=overrides)


def ping_model(cfg: dict[str, Any], model_key: str, timeout: float = 30.0) -> dict[str, Any]:
    """对单个 provider/model 发最小真实请求，返回分类状态（不泄露 Key）。"""
    if "/" not in model_key:
        return {"model_key": model_key, "status": "BAD_KEY_FORMAT", "ok": False, "detail": "需为 provider/model 格式"}
    provider, model_name = model_key.split("/", 1)
    pcfg = cfg.get("providers", {}).get(provider)
    if not pcfg:
        return {"model_key": model_key, "status": "UNKNOWN_PROVIDER", "ok": False, "detail": f"providers 下未定义 {provider}"}
    mcfg = (pcfg.get("models") or {}).get(model_name)
    if not mcfg:
        return {"model_key": model_key, "status": "MODEL_NOT_IN_CONFIG", "ok": False, "detail": f"provider {provider} 的 models 下未声明 {model_name}（请先在 YAML 的 models 里补充 id）"}

    env_name = pcfg.get("api_key_env", "")
    api_key = os.environ.get(env_name, "") if env_name else ""
    if not api_key:
        return {
            "model_key": model_key, "status": "MISSING_KEY_ENV", "ok": False,
            "detail": f"环境变量 {env_name or '(未配置 api_key_env)'} 未设置",
        }

    model_id = mcfg.get("id", model_name)
    url = pcfg.get("base_url", "").rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": [{"role": "user", "content": "Reply OK"}],
        "max_tokens": 8,
    }
    extra_body = (mcfg.get("extra_options") or {}).get("extra_body")
    if isinstance(extra_body, dict):
        payload.update(extra_body)

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace") or "{}")
            dt = time.time() - t0
            content = ""
            try:
                content = body["choices"][0]["message"].get("content") or ""
            except Exception:
                pass
            return {"model_key": model_key, "status": "OK", "ok": True, "latency_s": round(dt, 2), "detail": f"响应正常 ({dt:.2f}s, 返回 {len(content)} 字符)"}
    except urllib.error.HTTPError as e:
        dt = time.time() - t0
        raw = e.read().decode("utf-8", errors="replace")[:400]
        try:
            err = (json.loads(raw) or {}).get("error", {})
            msg = str(err.get("message") or raw)
            code = str(err.get("code") or "")
        except Exception:
            msg, code = raw, ""
        low = (msg + " " + code).lower()
        if e.code in (401, 403):
            status = "AUTH_BLOCKED_OR_INVALID"
        elif e.code == 429:
            status = "QUOTA_OR_BALANCE" if any(h in low for h in BALANCE_HINTS) else "RATE_LIMITED"
        elif e.code in (400, 404, 422) and ("model" in low or "模型" in msg):
            status = "MODEL_ID_INVALID"
        else:
            status = f"HTTP_{e.code}"
        return {"model_key": model_key, "status": status, "ok": False, "latency_s": round(dt, 2), "detail": msg[:180]}
    except Exception as e:
        return {"model_key": model_key, "status": "NETWORK_ERROR", "ok": False, "detail": str(e)[:180]}


def collect_slot_models(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    mapping = cfg.get("agent_model_mapping", {}) or {}
    rows = []
    for slot, agents in SLOT_TO_AGENTS.items():
        # 以该槽位第一个已配置的内部 Agent 为代表，列出全部涉及模型
        entries = [mapping.get(a, {}) for a in agents if mapping.get(a)]
        primary = entries[0].get("primary") or entries[0].get("default") if entries else None
        fbs = []
        for e in entries:
            for k in ("fallback", "literary_fallback"):
                v = e.get(k)
                if v and v != primary and v not in fbs:
                    fbs.append(v)
        rows.append({"slot": slot, "desc": SLOT_DESCRIPTIONS.get(slot, slot), "primary": primary, "fallbacks": fbs})
    return rows


def run_doctor(models_config_path: str, overrides: dict[str, Any] | None = None, ping: bool = True, timeout: float = 30.0) -> dict[str, Any]:
    cfg = load_expanded_config(models_config_path, overrides)
    rows = collect_slot_models(cfg)
    cache: dict[str, dict] = {}
    out_rows = []
    for r in rows:
        models_to_check = ([r["primary"]] if r["primary"] else []) + r["fallbacks"]
        checks = []
        for mk in models_to_check:
            if mk not in cache:
                cache[mk] = ping_model(cfg, mk, timeout=timeout) if ping else {
                    "model_key": mk,
                    "status": "KEY_SET" if _has_key_for(cfg, mk) else "MISSING_KEY_ENV",
                    "ok": _has_key_for(cfg, mk),
                    "detail": "仅检查环境变量（--no-ping）",
                }
            checks.append(cache[mk])
        out_rows.append({**r, "checks": checks})

    # 检查主译与核查是否同源（提示独立视角，不强制报错）
    t_model = next((r["primary"] for r in rows if r["slot"] == "translator"), None)
    c_model = next((r["primary"] for r in rows if r["slot"] == "checker"), None)
    t_prov = t_model.split("/")[0] if t_model else None
    c_prov = c_model.split("/")[0] if c_model else None
    cross_vendor_checker = bool(t_prov and c_prov and t_prov != c_prov)

    translator_ok = False
    for r in out_rows:
        if r["slot"] == "translator":
            # 主译主模型或任一 fallback 可用即视为可用（fallback 可在主模型失败时接管）
            translator_ok = any(c["ok"] for c in r["checks"])

    report = {
        "config": models_config_path,
        "translator_usable": translator_ok,
        "checker_cross_vendor": cross_vendor_checker,
        "slots": out_rows,
    }
    return report


def _has_key_for(cfg: dict[str, Any], model_key: str) -> bool:
    if "/" not in model_key:
        return False
    provider = model_key.split("/", 1)[0]
    env = (cfg.get("providers", {}).get(provider) or {}).get("api_key_env", "")
    return bool(env and os.environ.get(env))


def format_doctor_text(report: dict[str, Any]) -> str:
    lines = []
    lines.append("=" * 86)
    lines.append("模型配置体检报告 (doctor)")
    lines.append("=" * 86)
    for r in report["slots"]:
        lines.append(f"【{r['slot']}】{r['desc']}")
        if not r["checks"]:
            lines.append("   (未配置模型)")
        for c in r["checks"]:
            mark = "✓" if c["ok"] else "✗"
            lines.append(f"  {mark} {c['model_key']:<32} [{c['status']}] {c['detail']}")
    lines.append("-" * 86)
    t_ok = report["translator_usable"]
    lines.append(f"主译槽位可用性: {'可用' if t_ok else '不可用（请修复 Key 或模型配置后再跑）'}")
    lines.append(
        "核查视角独立性: "
        + ("核查与主译跨厂商（异源视角，较能发现主译盲区）" if report["checker_cross_vendor"] else "核查与主译同厂商（同源视角；可用 checker 槽位指向另一厂商模型增强独立性）")
    )
    lines.append("=" * 86)
    return "\n".join(lines)
